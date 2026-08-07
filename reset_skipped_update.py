from PyQt6.QtCore import QSettings

settings = QSettings("edemidov.com", "Mass Spec Processing")

settings.setValue('skipped_major_version', 0)
settings.setValue('skipped_minor_version', 0)
