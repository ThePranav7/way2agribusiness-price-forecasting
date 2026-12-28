from django.urls import path
from prices.views import health, forecast
urlpatterns = [path("api/health/", health), path("api/forecast/", forecast)]
