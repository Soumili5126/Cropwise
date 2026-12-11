"""Root routes for the crop prediction API."""

from django.urls import include, path

urlpatterns = [path("api/", include("predictions.urls"))]
