from django.urls import path
from . import views

urlpatterns = [
    path('', views.predict_email, name='predict_email'),
    path('history/', views.scan_history, name='scan_history'),
    path('analytics/', views.threat_analytics, name='threat_analytics'),
    path('report/<int:scan_id>/', views.forensic_report, name='forensic_report'),
    path('report/<int:scan_id>/pdf/', views.forensic_report_pdf, name='forensic_report_pdf'),
]