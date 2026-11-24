# fix_imports.py
import os
import re

def fix_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 替换所有相对导入
    content = content.replace('from ..config import', 'from config import')
    content = content.replace('from ..utils.', 'from utils.')
    content = content.replace('from ..core.', 'from core.')
    content = content.replace('from ..models.', 'from models.')
    content = content.replace('from ..views.', 'from views.')
    content = content.replace('from .config import', 'from config import')
    content = content.replace('from .utils.', 'from utils.')
    content = content.replace('from .core.', 'from core.')
    content = content.replace('from .models.', 'from models.')
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'已修复: {filepath}')

# 遍历所有Python文件
for root, dirs, files in os.walk('.'):
    for file in files:
        if file.endswith('.py') and file != 'fix_imports.py':
            filepath = os.path.join(root, file)
            try:
                fix_file(filepath)
            except:
                pass

print('所有导入已修复！现在运行 python main.py')