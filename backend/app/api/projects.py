from typing import List

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from ..models.settings import SegmentationConfig

from ..models.project import (
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
    generate_uuid,
    get_timestamp,
)
from ..services.database import get_db_connection

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])


class ProjectListResponse(BaseModel):
    projects: List[ProjectResponse]


def row_to_project_response(row) -> ProjectResponse:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT COUNT(*) as count FROM images WHERE project_id = ?", (row["id"],)
    )
    image_count = cursor.fetchone()["count"]
    conn.close()

    return ProjectResponse(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        settings_json=row["settings_json"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        image_count=image_count,
    )


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
def create_project(project_data: ProjectCreate):
    conn = get_db_connection()
    cursor = conn.cursor()

    project_id = generate_uuid()
    timestamp = get_timestamp()

    if project_data.settings:
        settings_json = project_data.settings.to_json()
    else:
        settings_json = SegmentationConfig().to_json()

    try:
        cursor.execute(
            """
            INSERT INTO projects (id, name, description, settings_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                project_data.name,
                project_data.description,
                settings_json,
                timestamp,
                timestamp,
            ),
        )
        conn.commit()
    except Exception as e:
        conn.close()
        if "UNIQUE constraint failed" in str(e):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Project name must be unique",
            )
        raise HTTPException(status_code=status.HTTP_500_DETAIL, detail=str(e))

    cursor.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
    row = cursor.fetchone()
    conn.close()

    return row_to_project_response(row)


@router.get("", response_model=ProjectListResponse)
def list_projects():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM projects ORDER BY updated_at DESC")
    rows = cursor.fetchall()
    conn.close()

    projects = [row_to_project_response(row) for row in rows]
    return ProjectListResponse(projects=projects)


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found"
        )

    return row_to_project_response(row)


@router.patch("/{project_id}", response_model=ProjectResponse)
def update_project(project_id: str, project_data: ProjectUpdate):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found"
        )

    updates = []
    params = []

    if project_data.name is not None:
        updates.append("name = ?")
        params.append(project_data.name)
    if project_data.description is not None:
        updates.append("description = ?")
        params.append(project_data.description)
    if project_data.settings is not None:
        updates.append("settings_json = ?")
        params.append(project_data.settings.to_json())

    updates.append("updated_at = ?")
    params.append(get_timestamp())
    params.append(project_id)

    try:
        cursor.execute(f"UPDATE projects SET {', '.join(updates)} WHERE id = ?", params)
        conn.commit()
    except Exception as e:
        conn.close()
        if "UNIQUE constraint failed" in str(e):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Project name must be unique",
            )
        raise HTTPException(status_code=status.HTTP_500_DETAIL, detail=str(e))

    cursor.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
    row = cursor.fetchone()
    conn.close()

    return row_to_project_response(row)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: str):
    from ..services.storage import StorageService

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found"
        )

    cursor.execute("DELETE FROM projects WHERE id = ?", (project_id,))
    conn.commit()
    conn.close()

    StorageService.delete_project_files(project_id)
