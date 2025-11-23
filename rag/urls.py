from django.urls import path
from .views import PolicyUploadView, AskView

urlpatterns = [
    path("policies/upload/", PolicyUploadView.as_view(), name="policy-upload"),
    path("ask/", AskView.as_view(), name="ask"),
]
