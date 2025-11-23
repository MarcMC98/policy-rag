from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.authentication import SessionAuthentication

from .serializers import PolicyDocumentSerializer, AskSerializer
from .services.rag_engine import (
    index_document,
    ask,
    extract_text_and_meta,
    retrieve,
    format_context,
    generate_answer,
    cfg_int
)


@login_required
def index(request):
    # Only logged-in users can open chat page
    return render(request, "index.html")


class PolicyUploadView(APIView):
    """
    Upload policy docs. You should keep this admin-only in real usage.
    For now it requires login.
    """
    authentication_classes = [SessionAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request):
        ser = PolicyDocumentSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)

        doc = ser.save()

        # ---- NEW: multi-format extraction (txt/pdf/docx/md) ----
        try:
            text, file_meta = extract_text_and_meta(doc.file.path)
        except Exception as e:
            # If file unsupported or extraction fails, mark inactive and return error
            doc.is_active = False
            doc.save(update_fields=["is_active"])
            return Response(
                {"error": f"Failed to read file: {str(e)}"},
                status=status.HTTP_400_BAD_REQUEST
            )

        metadata = {
            "department": doc.department,
            "access_level": doc.access_level,
            "is_active": doc.is_active,
            **file_meta
        }

        num_chunks = index_document(doc.id, doc.title, text, metadata)

        return Response({
            "message": "Document uploaded and indexed.",
            "doc_id": doc.id,
            "chunks_indexed": num_chunks
        })


class AskView(APIView):
    """
    RBAC enforced here:
    - employee group => only "employees"
    - hr group => "employees" + "hr_only"
    """
    authentication_classes = [SessionAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request):
        ser = AskSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)

        question = ser.validated_data["question"]
        user = request.user

        # ---- RBAC RULES ----
        is_hr = user.groups.filter(name="hr").exists()
        is_employee = user.groups.filter(name="employee").exists()

        if not (is_hr or is_employee):
            return Response(
                {"error": "You are not assigned to employee/hr group."},
                status=status.HTTP_403_FORBIDDEN
            )

        if is_hr:
            # HR can see both employee+hr docs.
            top_k = cfg_int("TOP_K", 5)

            hits_emp = retrieve(
                question,
                filters={"is_active": True, "access_level": "employees"}
            )
            hits_hr = retrieve(
                question,
                filters={"is_active": True, "access_level": "hr_only"}
            )

            hits = (hits_emp + hits_hr)[:top_k]
            context = format_context(hits)
            answer = generate_answer(question, context)

            citations = [
                {
                    "source": h["meta"].get("source"),
                    "chunk_index": h["meta"].get("chunk_index"),
                    "distance": h["distance"],
                    "access_level": h["meta"].get("access_level")
                }
                for h in hits
            ]

        else:
            # employee can only see employee-level docs
            filters = {"is_active": True, "access_level": "employees"}
            answer, citations = ask(question, filters=filters)

            citations = [
                {**c, "access_level": "employees"} for c in citations
            ]

        return Response({
            "question": question,
            "answer": answer,
            "citations": citations
        })
