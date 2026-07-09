conda env create -f environment.yml

# Сначала установите Nuitka со всеми плагинами
pip install "Nuitka[all]"

# Затем компилируйте с плагинами
nuitka --standalone --onefile --enable-plugin=pyqt5  --enable-plugin=numpy src/launch.py