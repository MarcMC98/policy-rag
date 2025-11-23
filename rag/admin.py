from django.contrib import admin
from django.utils.html import format_html
from .models import PolicyDocument
from .services.rag_engine import extract_text_and_meta, index_document


@admin.register(PolicyDocument)
class PolicyDocumentAdmin(admin.ModelAdmin):
    list_display = ("title", "uploaded_at", "department", "access_level", "is_active", "indexed_status")
    list_filter = ("department", "access_level", "is_active")
    search_fields = ("title",)

    def indexed_status(self, obj):
        """
        Simple visual indicator in admin.
        We can't read per-doc count easily from Chroma here without more querying,
        so we show status based on is_active + file presence.
        """
        if obj.file and obj.is_active:
            return format_html('<span style="color: #2e7d32; font-weight:600;">Indexed</span>')
        return format_html('<span style="color: #c62828; font-weight:600;">Not indexed</span>')

    indexed_status.short_description = "Index status"

    def save_model(self, request, obj, form, change):
        """
        Called every time an admin creates/updates a PolicyDocument.
        We save first (so file.path exists), then extract text and index vectors.
        """

        # 1) Save to DB + ensure file is written to disk
        super().save_model(request, obj, form, change)

        # 2) If no file or inactive, skip indexing
        if not obj.file or not obj.is_active:
            return

        # 3) Extract text from txt/pdf/docx/md
        try:
            text, file_meta = extract_text_and_meta(obj.file.path)
        except Exception as e:
            # Disable the document to avoid poisoning the index
            obj.is_active = False
            obj.save(update_fields=["is_active"])
            self.message_user(
                request,
                f"Indexing failed for '{obj.title}': {e}. Document marked inactive.",
                level="ERROR"
            )
            return

        # 4) Build metadata for RAG + RBAC
        metadata = {
            "department": obj.department,
            "access_level": obj.access_level,
            "is_active": obj.is_active,
            **file_meta,
        }

        # 5) Index into Chroma (rag_engine deletes old chunks for this doc_id)
        try:
            num_chunks = index_document(obj.id, obj.title, text, metadata)
            self.message_user(
                request,
                f"'{obj.title}' indexed successfully ({num_chunks} chunks)."
            )
        except Exception as e:
            self.message_user(
                request,
                f"Indexing failed for '{obj.title}': {e}",
                level="ERROR"
            )
