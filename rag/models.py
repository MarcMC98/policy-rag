from django.db import models

class PolicyDocument(models.Model):
    ACCESS_CHOICES = [
        ("employees", "Employees"),
        ("hr_only", "HR Only"),
    ]

    title = models.CharField(max_length=255)
    file = models.FileField(upload_to="policies/")
    uploaded_at = models.DateTimeField(auto_now_add=True)

    # keep department if you want (not required for RBAC)
    department = models.CharField(max_length=64, blank=True, default="")

    access_level = models.CharField(
        max_length=32,
        choices=ACCESS_CHOICES,
        default="employees"
    )

    is_active = models.BooleanField(default=True)

    def __str__(self):
        return self.title
