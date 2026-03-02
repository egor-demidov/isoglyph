from PyInstaller.utils.hooks import collect_dynamic_libs, collect_data_files

# Collect pyopenms shared libs and any dylibs it ships
binaries = collect_dynamic_libs("pyopenms")

# Collect non-code data files if pyopenms ships any (harmless if empty)
datas = collect_data_files("pyopenms")
