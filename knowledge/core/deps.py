from functools import lru_cache

from fastapi import Depends

from knowledge.services.import_file_service import ImportFileService
from knowledge.services.task_service import TaskService
from knowledge.services.query_service import QueryService


@lru_cache
def get_task_service() -> TaskService:
    return TaskService()


@lru_cache
def get_import_file_service(
    task_service: TaskService = Depends(get_task_service),
) -> ImportFileService:
    return ImportFileService(task_service)


@lru_cache
def get_query_service() -> QueryService:
    return QueryService()