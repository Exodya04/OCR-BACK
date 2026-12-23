from .base import DocumentClassification, DocumentType, ExtractionBase, StrictModel
from .birth_certificate import BirthCertificateData
from .death_certificate import DeathCertificateData
from .driver_license import DriverLicenseData
from .ine import INEData
from .passport import PassportData

__all__ = [
    "BirthCertificateData",
    "DeathCertificateData",
    "DocumentClassification",
    "DocumentType",
    "DriverLicenseData",
    "ExtractionBase",
    "INEData",
    "PassportData",
    "StrictModel",
]
