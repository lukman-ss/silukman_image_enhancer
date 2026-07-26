#!/usr/bin/env python
import argparse
import csv
import logging
from pathlib import Path
import sys

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def validate_manifest(manifest_path: Path) -> bool:
    if not manifest_path.exists():
        logger.error(f"Manifest file not found: {manifest_path}")
        return False
        
    logger.info(f"Validating dataset release manifest: {manifest_path}")
    
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        
        if "license_status" not in reader.fieldnames:
            logger.error("Manifest is missing 'license_status' column.")
            return False
            
        failed_images = []
        for row in reader:
            status = row.get("license_status", "").strip()
            if status != "VERIFIED":
                failed_images.append((row.get("image_id", "Unknown"), status))
                
    if failed_images:
        logger.error(f"Validation FAILED! Found {len(failed_images)} images with restricted licenses:")
        for img_id, status in failed_images:
            logger.error(f" - {img_id}: {status}")
        logger.error("Images with UNKNOWN, RESTRICTED, or INTERNAL_ONLY licenses CANNOT be packaged for release.")
        return False
        
    logger.info("Validation PASSED. All images are VERIFIED.")
    return True

def main():
    parser = argparse.ArgumentParser(description="Validate a dataset manifest for public release.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to the manifest.csv file to validate")
    
    args = parser.parse_args()
    success = validate_manifest(Path(args.manifest))
    
    if not success:
        sys.exit(1)
        
if __name__ == "__main__":
    main()
