"""
Firebase Firestore uploader for inference results.
Gracefully no-ops if Firebase is not configured.
"""
import os
import json
from datetime import datetime

_firestore_db = None
_firebase_available = False

def _init_firebase():
    """Initialize Firebase Admin SDK (once). Returns True if successful."""
    global _firestore_db, _firebase_available

    if _firestore_db is not None:
        return _firebase_available

    key_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serviceAccountKey.json")

    if not os.path.exists(key_path):
        print("[Firebase] serviceAccountKey.json not found – Firebase upload disabled.")
        _firebase_available = False
        return False

    try:
        import firebase_admin
        from firebase_admin import credentials, firestore

        cred = credentials.Certificate(key_path)
        firebase_admin.initialize_app(cred)
        _firestore_db = firestore.client()
        _firebase_available = True
        print("[Firebase] Initialized successfully.")
        return True
    except Exception as e:
        print(f"[Firebase] Init failed: {e}")
        _firebase_available = False
        return False


def is_firebase_available():
    """Check if Firebase is configured and ready."""
    _init_firebase()
    return _firebase_available


def upload_results(result_dict):
    """
    Upload inference results to Firestore collection 'inference_results'.
    Returns the document ID on success, or None on failure.
    """
    if not _init_firebase():
        print("[Firebase] Skipping upload – not configured.")
        return None

    try:
        doc_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        doc_ref = _firestore_db.collection("inference_results").document(doc_id)
        doc_ref.set(result_dict)
        print(f"[Firebase] Uploaded results as document: {doc_id}")
        return doc_id
    except Exception as e:
        print(f"[Firebase] Upload failed: {e}")
        return None
