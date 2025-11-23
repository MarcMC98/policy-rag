from rest_framework import serializers
from .models import PolicyDocument

class PolicyDocumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = PolicyDocument
        fields = (
            "id", "title", "file",
            "department", "access_level",
            "is_active", "uploaded_at"
        )

class AskSerializer(serializers.Serializer):
    question = serializers.CharField()
