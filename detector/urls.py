from django.urls import path
from . import views

urlpatterns = [
    path('', views.predict_email, name='predict_email'),
    path('signup/', views.signup_view, name='signup'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.user_logout, name='user_logout'),
    path('history/', views.scan_history, name='scan_history'),
    path('analytics/', views.threat_analytics, name='threat_analytics'),
    path('report/<int:scan_id>/', views.forensic_report, name='forensic_report'),
    path('report/<int:scan_id>/pdf/', views.forensic_report_pdf, name='forensic_report_pdf'),
    path('report/<int:scan_id>/false-positive/', views.report_false_positive, name='report_false_positive'),
    path('admin-dashboard/', views.admin_dashboard, name='admin_dashboard'),
]