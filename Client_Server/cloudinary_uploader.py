"""
Cloudinary uploader for unhealthy plant images (Diseased / Weed).
Gracefully no-ops if Cloudinary is not configured.
"""
import os
import cloudinary
import cloudinary.uploader

_cloudinary_available = False
_initialized = False


def _init_cloudinary():
    """Initialize Cloudinary from environment variables (once). Returns True if successful."""
    global _cloudinary_available, _initialized

    if _initialized:
        return _cloudinary_available

    _initialized = True

    # Load .env if python-dotenv is available
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    except ImportError:
        pass

    cloud_name = os.environ.get("CLOUDINARY_CLOUD_NAME")
    api_key = os.environ.get("CLOUDINARY_API_KEY")
    api_secret = os.environ.get("CLOUDINARY_API_SECRET")

    if not all([cloud_name, api_key, api_secret]):
        print("[Cloudinary] Credentials not found in environment – upload disabled.")
        _cloudinary_available = False
        return False

    try:
        cloudinary.config(
            cloud_name=cloud_name,
            api_key=api_key,
            api_secret=api_secret,
            secure=True,
        )
        _cloudinary_available = True
        print("[Cloudinary] Initialized successfully.")
        return True
    except Exception as e:
        print(f"[Cloudinary] Init failed: {e}")
        _cloudinary_available = False
        return False


def is_cloudinary_available():
    """Check if Cloudinary is configured and ready."""
    _init_cloudinary()
    return _cloudinary_available


def upload_unhealthy_images(batch_dir, detailed_results, batch_id="unknown"):
    """
    Upload images classified as 'Diseased' or 'Weed' to Cloudinary.

    Args:
        batch_dir:        Path to the folder containing the batch images.
        detailed_results: List of dicts from inference, each having
                          { metadata: { filename }, prediction, confidence }.
        batch_id:         Batch identifier used as the Cloudinary sub-folder.

    Returns:
        List of { filename, prediction, confidence, cloudinary_url } for uploaded images,
        or an empty list on failure / not configured.
    """
    if not _init_cloudinary():
        print("[Cloudinary] Skipping upload – not configured.")
        return []

    unhealthy = [
        r for r in detailed_results
        if r.get("prediction") in ("Diseased", "Weed")
    ]

    if not unhealthy:
        print("[Cloudinary] No unhealthy images to upload.")
        return []

    uploaded = []
    folder = f"plant_disease/{batch_id}"

    for result in unhealthy:
        filename = result["metadata"]["filename"]
        file_path = os.path.join(batch_dir, filename)

        if not os.path.exists(file_path):
            print(f"[Cloudinary] File not found, skipping: {file_path}")
            continue

        try:
            resp = cloudinary.uploader.upload(
                file_path,
                folder=folder,
                public_id=os.path.splitext(filename)[0],
                overwrite=True,
                resource_type="image",
            )
            uploaded.append({
                "filename": filename,
                "prediction": result["prediction"],
                "confidence": result["confidence"],
                "cloudinary_url": resp.get("secure_url"),
            })
            print(f"[Cloudinary] Uploaded {filename} → {resp.get('secure_url')}")
        except Exception as e:
            print(f"[Cloudinary] Failed to upload {filename}: {e}")

    print(f"[Cloudinary] {len(uploaded)}/{len(unhealthy)} unhealthy images uploaded.")
    return uploaded
