# scripts/check_scale_info.py
"""
检查比例尺配置文件（按年份分片）

用法:
  "python" scripts/check_scale_info.py

索引文件按年份分片存放：
  data/scale_info_2021.json、scale_info_2022.json、...
本脚本会列出全部分片、分别打印条数与样例，再用合并后的表做匹配测试。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from config import Config
from utils.scale_bar import ScaleBarDrawer
from utils.year_index import load_index_file


def main():
    print(f"{'='*60}")
    print(f"比例尺配置检查（按年份分片）")
    print(f"{'='*60}")

    paths = Config.iter_scale_info_files()
    if not paths:
        print(f"❌ 未找到任何比例尺配置文件")
        print(f"   查找位置: {Config.DATA_DIR}")
        print(f"   期望文件名: {Config.SCALE_INFO_BASENAME}_<年份>.json"
              f" 或 {Config.SCALE_INFO_BASENAME}{Config.INDEX_EXTENSION}")
        return

    print(f"✅ 找到 {len(paths)} 份分片文件:")
    total = 0
    for path in paths:
        data = load_index_file(path)
        year = Config.parse_year_suffix(path) or '无年份'
        total += len(data)
        print(f"   [{year}] {os.path.basename(path)}  →  {len(data)} 条")

        # 显示每份的前 2 条记录
        for i, (key, value) in enumerate(list(data.items())[:2]):
            print(f"        {i+1}. {key}")
            print(f"           source_file: {value.get('source_file', 'N/A')}")
            print(f"           scan_width_m: {value.get('scan_width_m', 'N/A')}")
            print(f"           image_size: {value.get('image_width_px', 'N/A')}"
                  f"x{value.get('image_height_px', 'N/A')}")
    print(f"\n合并后总计: {total} 条（含跨分片重复键时会略少于各份之和）")

    # 测试比例尺绘制（走 ScaleBarDrawer，验证的是合并加载链路）
    print("\n测试比例尺绘制:")
    drawer = ScaleBarDrawer()
    print(f"  实际加载: {len(drawer.scale_info)} 条"
          f"  来自 {len(drawer.loaded_sources)} 份分片")

    image_dir = Config.IMAGE_DIR
    if not os.path.exists(image_dir):
        print(f"  图片目录不存在: {image_dir}")
        return

    image_files = [f for f in os.listdir(image_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp',
                                          '.tif', '.tiff'))]
    if not image_files:
        print("  没有找到测试图片（顶层为空，可考虑用 data_loader 递归列举）")
        return

    test_file = image_files[0]
    print(f"  测试图片: {test_file}")

    scale_info = drawer.get_scale_info(test_file)
    if not scale_info:
        print("  ❌ 未找到比例尺信息")
        return

    print("  ✅ 找到比例尺信息")
    print(f"     scan_width: {scale_info.get('scan_width_m')} m")
    print(f"     image_size: {scale_info.get('image_width_px')}"
          f"x{scale_info.get('image_height_px')}")

    # 直接从配置推算比例尺条长度（get_scale_bar_info 早已不存在，
    # 这里改用 draw_scale_bar 的真实路径做校验）
    image_path = None
    try:
        from utils.data_loader import DataLoader
        image_path = DataLoader().find_image_path(test_file)
    except Exception as error:  # noqa: BLE001
        print(f"     定位图片路径失败: {error}")
    image_path = image_path or os.path.join(image_dir, test_file)

    drawn = drawer.draw_scale_bar(image_path, display_width=600,
                                  display_height=600)
    if drawn is None:
        print("     ❌ 比例尺绘制失败（图片无法加载）")
        return

    has_red = any(r > 200 and g < 80 and b < 80
                  for r, g, b in drawn.convert('RGB').getdata())
    print(f"     ✅ 绘制完成，含红色比例尺条: {has_red}")


if __name__ == '__main__':
    main()
