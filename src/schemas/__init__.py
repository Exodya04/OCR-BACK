from .base import DocumentClassification, DocumentType, ExtractionBase, StrictModel
from .birth_certificate import BirthCertificateData
from .ine import INEData
from .passport import PassportData

__all__ = [
    "BirthCertificateData",
    "DocumentClassification",
    "DocumentType",
    "ExtractionBase",
    "INEData",
    "PassportData",
    "StrictModel",
]
