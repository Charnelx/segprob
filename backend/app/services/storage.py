import shutil
from pathlib import Path

from app.services.database import DATA_DIR


class StorageService:
    @staticmethod
    def get_project_dir(project_id: str) -> Path:
        return DATA_DIR / "projects" / project_id

    @staticmethod
    def get_images_dir(project_id: str) -> Path:
        return StorageService.get_project_dir(project_id) / "images"

    @staticmethod
    def get_masks_dir(project_id: str) -> Path:
        return StorageService.get_project_dir(project_id) / "masks"

    @staticmethod
    def get_boundaries_dir(project_id: str) -> Path:
        return StorageService.get_project_dir(project_id) / "boundaries"

    @staticmethod
    def get_crops_dir(project_id: str, image_id: str) -> Path:
        return StorageService.get_project_dir(project_id) / "crops" / image_id

    @staticmethod
    def get_analyses_dir(project_id: str) -> Path:
        return StorageService.get_project_dir(project_id) / "analyses"

    @staticmethod
    def create_project_dirs(project_id: str) -> None:
        dirs = [
            StorageService.get_images_dir(project_id),
            StorageService.get_masks_dir(project_id),
            StorageService.get_boundaries_dir(project_id),
            StorageService.get_analyses_dir(project_id),
        ]
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def store_image(
        project_id: str, image_id: str, filename: str, source_path: str
    ) -> str:
        StorageService.create_project_dirs(project_id)
        ext = Path(filename).suffix.lower()
        dest_path = StorageService.get_images_dir(project_id) / f"{image_id}{ext}"
        shutil.copy2(source_path, dest_path)
        return str(dest_path)

    @staticmethod
    def store_mask(project_id: str, image_id: str, mask_data: bytes) -> str:
        StorageService.create_project_dirs(project_id)
        mask_path = StorageService.get_masks_dir(project_id) / f"{image_id}.png"
        mask_path.write_bytes(mask_data)
        return f"/api/v1/results/projects/{project_id}/masks/{image_id}.png"

    @staticmethod
    def store_boundaries(project_id: str, image_id: str, boundary_data: bytes) -> str:
        StorageService.create_project_dirs(project_id)
        boundary_path = (
            StorageService.get_boundaries_dir(project_id) / f"{image_id}.png"
        )
        boundary_path.write_bytes(boundary_data)
        return f"/api/v1/results/projects/{project_id}/boundaries/{image_id}.png"

    @staticmethod
    def store_analysis(
        project_id: str, image_id: str, analysis_type: str, data: bytes
    ) -> str:
        StorageService.create_project_dirs(project_id)
        analyses_dir = StorageService.get_analyses_dir(project_id)
        analyses_dir.mkdir(parents=True, exist_ok=True)
        analysis_path = analyses_dir / f"{image_id}_{analysis_type}.png"
        analysis_path.write_bytes(data)
        return f"/api/v1/results/projects/{project_id}/analyses/{image_id}_{analysis_type}.png"

    @staticmethod
    def has_analysis(project_id: str, image_id: str) -> bool:
        analyses_dir = StorageService.get_analyses_dir(project_id)
        pca_path = analyses_dir / f"{image_id}_pca.png"
        attention_path = analyses_dir / f"{image_id}_attention.png"
        return pca_path.exists() and attention_path.exists()

    @staticmethod
    def url_to_file_path(url_path: str) -> Path | None:
        if not url_path.startswith("/api/v1/results/"):
            return None
        relative_path = url_path[len("/api/v1/results/") :]
        return DATA_DIR / relative_path

    @staticmethod
    def store_crop(
        project_id: str, image_id: str, segment_id: int, crop_data: bytes
    ) -> str:
        crops_dir = StorageService.get_crops_dir(project_id, image_id)
        crops_dir.mkdir(parents=True, exist_ok=True)
        crop_path = crops_dir / f"segment_{segment_id}.png"
        crop_path.write_bytes(crop_data)
        return str(crop_path)

    @staticmethod
    def delete_project_files(project_id: str) -> None:
        project_dir = StorageService.get_project_dir(project_id)
        if project_dir.exists():
            shutil.rmtree(project_dir)

    @staticmethod
    def delete_image_files(project_id: str, image_id: str) -> None:
        images_dir = StorageService.get_images_dir(project_id)
        for file in images_dir.glob(f"{image_id}.*"):
            file.unlink()

        masks_dir = StorageService.get_masks_dir(project_id)
        for file in masks_dir.glob(f"{image_id}.*"):
            file.unlink()

        boundaries_dir = StorageService.get_boundaries_dir(project_id)
        for file in boundaries_dir.glob(f"{image_id}.*"):
            file.unlink()

        analyses_dir = StorageService.get_analyses_dir(project_id)
        for file in analyses_dir.glob(f"{image_id}_*.png"):
            file.unlink()

        crops_dir = StorageService.get_crops_dir(project_id, image_id)
        if crops_dir.exists():
            shutil.rmtree(crops_dir)

    @staticmethod
    def get_image_path(project_id: str, image_id: str) -> Path | None:
        images_dir = StorageService.get_images_dir(project_id)
        files = list(images_dir.glob(f"{image_id}.*"))
        return files[0] if files else None
