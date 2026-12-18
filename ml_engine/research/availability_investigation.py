"""Bounded read-only source availability investigation; never writes captures."""
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import requests

from ml_engine.data_collection.config import APIConfig
from ml_engine.research.controlled_acquisition import ControlledDataGovClient, ARCHIVE, IDENTITY, PRICES, version_class
from ml_engine.research.collection_monitoring import collection_report, FIELDS
from ml_engine.research.issue_time_capture import normalize_observation_date
from ml_engine.research.prospective_readiness import price


class ObservedSession:
    def __init__(self, session=None): self.session=session or requests.Session(); self.responses=[]
    def get(self, url, **kwargs):
        try: response=self.session.get(url,**kwargs)
        except requests.RequestException:
            self.responses.append({'transport':'connection_or_timeout','http_status':None,'content_type':None});raise
        self.responses.append({'transport':'response','http_status':response.status_code,'content_type':response.headers.get('Content-Type','')})
        return response


def safe_endpoint(url):
    p=urlsplit(url)
    return urlunsplit((p.scheme,p.hostname or '',p.path,'',''))


def query(client, filters, *, label, page_size=25):
    """Fetch exactly one page; completeness is established only for a short page."""
    session=client.session; session.responses.clear()
    started=datetime.now(timezone.utc).isoformat()
    params=client.build_params(0,page_size,filters)
    params={k:v for k,v in params.items() if k!='api-key'}
    meta={'query':label,'endpoint':safe_endpoint(client.config.resolved_endpoint),'source_id':client.config.resource_id,'request_parameters':params,'started_at_utc':started,'page_size':page_size,'max_pages':1}
    try:
        payload=client.fetch_page(0,page_size,filters)
        meta.update(result='success',retrieved_at_utc=datetime.now(timezone.utc).isoformat(),api_status=payload.get('status'),api_error_present='error' in payload,total=payload.get('total'),count=payload.get('count'),offset=payload.get('offset'),limit=payload.get('limit'),records_returned=len(payload['records']),body_fields=sorted(payload.keys()),response_structure='object with records list',page_sha256=__import__('ml_engine.research.issue_time_capture',fromlist=['digest']).digest(payload))
        valid_scope=all(all(str(r.get(k,''))==v for k,v in [('State',filters['state']),('District',filters['district']),('Commodity',filters['commodity'])]) for r in payload['records'])
        valid_date=not filters.get('arrival_date') or all(normalize_observation_date(r.get('Arrival_Date'))==filters['arrival_date'] for r in payload['records'])
        meta['scope_matches']=valid_scope;meta['date_filter_matches']=valid_date
        total=payload.get('total'); count=len(payload['records']); offset=payload.get('offset',0)
        meta['pagination_complete']=count<page_size and (total is None or offset+count>=total)
        meta['pagination_note']='complete short page' if meta['pagination_complete'] else 'single-page bound; full result not established'
        rows=payload['records']
    except Exception as exc:
        meta.update(result='error',error_type=type(exc).__name__,retrieved_at_utc=datetime.now(timezone.utc).isoformat(),pagination_complete=False)
        rows=[]
    meta['http_attempts']=list(session.responses)
    return meta,rows


def analyse(query_results, archive=ARCHIVE):
    runs,versions,series,checks,_=collection_report(archive)
    if any(x['status']!='pass' for x in checks): raise ValueError('Archive verification failed')
    exact={tuple(s[k] for k in FIELDS):s for s in series}
    seen_versions={v['source_record_sha256'] for v in versions}
    seen_keys=defaultdict(set)
    for run in runs:
        path=Path(archive)/run['run_id']; manifest=json.loads((path/'manifest.json').read_text())
        for p in manifest['pages']:
            for row in json.loads((path/p['file']).read_text())['records']:
                key=tuple(row.get(k) for k in IDENTITY)
                seen_keys[(manifest['source_id'],key)].add(tuple(row.get(k) for k in PRICES))
    discovered=defaultdict(list); candidates=[]; quality=[]
    for meta,rows in query_results:
        dup=Counter(json.dumps(r,sort_keys=True,ensure_ascii=False) for r in rows)
        modal=defaultdict(set)
        invalid_dates=missing_identity=missing_prices=invalid_prices=invalid_relationships=0
        for row in rows:
            key=tuple(row.get(k) for k in ('State','District','Commodity','Market','Variety','Grade'))
            d=normalize_observation_date(row.get('Arrival_Date'))
            values=[price(row.get(k)) for k in PRICES]
            valid=bool(d and all(v is not None and str(v).strip() for v in key) and all(v is not None for v in values) and values[0]<=values[1]<=values[2])
            invalid_dates+=int(not d)
            missing_identity+=int(any(v is None or not str(v).strip() for v in key))
            missing_prices+=sum(row.get(k) is None or not str(row.get(k)).strip() for k in PRICES)
            invalid_prices+=sum(bool(row.get(k) is not None and str(row.get(k)).strip() and price(row.get(k)) is None) for k in PRICES)
            invalid_relationships+=int(all(v is not None for v in values) and not values[0]<=values[1]<=values[2])
            classification,fp,_=version_class(row,meta['source_id'],seen_versions,seen_keys)
            modal[(key,d)].add(str(row.get('Modal_Price')))
            if key in exact:
                newer=bool(d and exact[key]['latest_observation_date'] and d>exact[key]['latest_observation_date'])
                entry={'query':meta['query'],**dict(zip(FIELDS,key)),'observation_date':d,'latest_retained_date':exact[key]['latest_observation_date'],'newer':newer,'version_classification':classification,'fingerprint':fp,'min_price':row.get('Min_Price'),'modal_price':row.get('Modal_Price'),'max_price':row.get('Max_Price'),'valid_basic_quality':valid,'source_publication_at_utc':None,'source_revision_at_utc':None,'units':'unverified'}
                discovered[key].append(entry)
                if newer: candidates.append(entry)
        quality.append({'query':meta['query'],'records':len(rows),'invalid_date_records':invalid_dates,'missing_identity_records':missing_identity,'missing_price_fields':missing_prices,'invalid_nonpositive_price_fields':invalid_prices,'invalid_price_relationship_records':invalid_relationships,'exact_duplicate_occurrences':sum(n-1 for n in dup.values()),'conflicting_modal_keys':sum(len(v)>1 for v in modal.values())})
    availability=[]
    for key,s in exact.items():
        found=discovered[key]; dates=sorted(x['observation_date'] for x in found if x['observation_date'])
        availability.append({**dict(zip(FIELDS,key)),'latest_retained_date':s['latest_observation_date'],'latest_returned_date':dates[-1] if dates else None,'newer_found':any(x['newer'] for x in found),'identical_returned':sum(x['version_classification']=='identical' for x in found),'returned_records':len(found),'coverage':'queried pages only; absence not proof of source absence'})
    return availability,candidates,quality


if __name__=='__main__':
    import argparse,sys
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    c=replace(APIConfig.from_env(),timeout_seconds=10,max_retries=1,page_size=25)
    client=ControlledDataGovClient(c,retry_delay=2,session=ObservedSession())
    base={'state':'West Bengal','district':'Nadia','commodity':'Onion'}
    results=[query(client,{**base,'arrival_date':'2026-12-15'},label='current_exact'),query(client,{**base,'arrival_date':'2026-12-13'},label='previous_exact'),query(client,base,label='unfiltered_first_page')]
    # Explicit safe fields only; no credential, request URL or headers from HTTP objects.
    a.output.write_text(json.dumps([{'metadata':m,'records':r} for m,r in results],ensure_ascii=False,indent=2))
    print(json.dumps([m for m,r in results],ensure_ascii=False))
    if all(m['result']!='success' for m,r in results): sys.exit(2)
