# main.py
import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt5.QtWidgets import QApplication
from views.main_window import MainWindow
from config import Config

def main():
    Config.create_directories()
    
    app = QApplication(sys.argv)
    app.setApplicationName('STM图像标注与分类系统')
    app.setOrganizationName('STM Lab')
    app.setStyle('Fusion')
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()