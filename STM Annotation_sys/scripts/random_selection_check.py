# scripts/random_selection_check.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from config import Config
from utils.data_loader import DataLoader

def check_random_selection():
    """检查随机选择的结果"""
    data_loader = DataLoader()
    
    mapping_stats = data_loader.get_mapping_statistics()
    print("\n数据映射统计:")
    print(f"  总图片数: {mapping_stats['total_images']}")
    print(f"  匹配JSON: {mapping_stats['matched_jsons']}")
    print(f"  匹配率: {mapping_stats['match_rate']:.1%}")
    
    selection_file = os.path.join(Config.DATA_DIR, 'random_selection.json')
    if os.path.exists(selection_file):
        with open(selection_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"\n随机选择文件:")
        print(f"  时间: {data['timestamp']}")
        print(f"  选择数量: {data['total_selected']}")
        
        images = [item['image'] for item in data['images']]
        print(f"  唯一图片: {len(set(images))}")
        
        print("\n前10个随机选择的图片:")
        for i, item in enumerate(data['images'][:10]):
            print(f"  {i+1}. {item['image']} -> {item['json']}")
    else:
        print("\n未找到随机选择文件")

if __name__ == '__main__':
    check_random_selection()