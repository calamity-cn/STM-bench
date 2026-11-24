# utils/scale_bar.py
import os
import json
from typing import Optional, Dict, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from config import Config

class ScaleBarDrawer:
    """比例尺绘制器
    
    比例尺信息来自 data/ 下的 scale_info 分片。上游导出脚本按年份
    分片写文件（scale_info_2021.json、scale_info_2022.json、...），
    这里会把**全部分片合并**成一张表，所以新增年份无需改代码。
    """
    
    def __init__(self, year: Optional[str] = None):
        """
        Args:
            year: 只加载指定年份的分片；None（默认）= 加载全部并合并。
        """
        self.scale_info = {}
        self.loaded_sources = []
        self.requested_year = year
        self.load_scale_info()
    
    def load_scale_info(self, year: Optional[str] = None):
        """加载比例尺信息（按年份分片，全部合并）。

        分片顺序由 Config.iter_scale_info_files() 给出：优先级从低到高，
        不带年份的旧命名最先加载（最易被覆盖），带年份的分片按年份升序。
        """
        if year is not None:
            self.requested_year = year

        paths = Config.iter_scale_info_files()
        if self.requested_year:
            wanted = Config.year_suffix(self.requested_year)
            paths = [p for p in paths if wanted in os.path.basename(p)]

        if not paths:
            self.scale_info = {}
            self.loaded_sources = []
            if self.requested_year:
                print('未找到 %s 年份的比例尺配置文件 (data/%s_*.json)'
                      % (self.requested_year, Config.SCALE_INFO_BASENAME))
            else:
                print('比例尺配置文件不存在: %s'
                      % Config.scale_info_path())
            return

        merged: Dict = {}
        report = []
        for path in paths:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except Exception as e:
                print('加载比例尺信息失败 %s: %s' % (path, e))
                continue
            if not isinstance(data, dict):
                print('比例尺信息格式异常(非对象)，已跳过: %s' % path)
                continue
            year_tag = Config.parse_year_suffix(path) or '无年份'
            report.append((os.path.basename(path), year_tag, len(data)))
            # 后面的分片覆盖前面的同名键
            merged.update(data)

        self.scale_info = merged
        self.loaded_sources = report

        if report:
            detail = '  '.join('%s(%s): %d' % (name, tag, count)
                               for name, tag, count in report)
            print('加载比例尺信息: %d 条记录  来自 %d 份分片 [%s]'
                  % (len(merged), len(report), detail))
        else:
            print('比例尺信息为空: 找到 %d 份分片但均无法读取' % len(paths))
    
    def get_scale_info(self, image_filename: str) -> Optional[Dict]:
        """获取图片的比例尺信息"""
        if not image_filename:
            return None
        image_filename = os.path.basename(image_filename)

        # 直接匹配
        if image_filename in self.scale_info:
            return self.scale_info[image_filename]
        
        # 尝试去掉扩展名匹配
        base_name = os.path.splitext(image_filename)[0]
        if base_name in self.scale_info:
            return self.scale_info[base_name]
        
        # 尝试匹配部分文件名
        for key in self.scale_info.keys():
            if key in image_filename or image_filename in key:
                return self.scale_info[key]
        
        return None

    
    def draw_scale_bar(self, image_path: str, display_width: int = None, 
                       display_height: int = None) -> Optional[Image.Image]:
        """
        在图像上绘制比例尺（不缩放原图）
        
        Args:
            image_path: 图片路径
            display_width: 显示宽度（用于计算比例尺大小）
            display_height: 显示高度（用于计算比例尺大小）
            
        Returns:
            带比例尺的PIL图像（原图尺寸）
        """
        # 加载图像（不缩放）
        try:
            img = Image.open(image_path)
        except Exception as e:
            print(f"加载图像失败: {e}")
            return None
        
        # 获取文件名
        filename = os.path.basename(image_path)
        
        # 获取比例尺信息
        scale_info = self.get_scale_info(filename)
        if not scale_info:
            # 没有比例尺信息，返回原图
            return img
        
        # 获取扫描宽度
        scan_width_m = scale_info.get('scan_width_m')
        image_width_px = scale_info.get('image_width_px')
        
        if not scan_width_m or not image_width_px:
            return img
        
        # 保持原图尺寸
        img_width = img.width
        img_height = img.height
        
        # 计算每像素代表的纳米数
        nm_per_pixel = (scan_width_m * 1e9) / image_width_px
        
        # 目标比例尺长度：使用 Config 中的比例（50% = 半张照片）
        target_ratio = Config.SCALE_BAR_RATIO
        target_nm = img_width * nm_per_pixel * target_ratio
        
        # 目标比例尺长度（纳米）- 取整到合适的值
        target_lengths = [100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1]
        scale_length_nm = min(target_lengths, key=lambda x: abs(x - target_nm))
        
        # 计算比例尺条像素宽度（在原图上）
        scale_bar_pixels = int(scale_length_nm / nm_per_pixel)
        
        # 比例尺参数
        padding = Config.SCALE_BAR_PADDING
        bar_height = Config.SCALE_BAR_HEIGHT
        bar_color = Config.SCALE_BAR_COLOR  # 最显眼大红色 #FF0000
        
        # 两端竖线高度 - 改短，只有比例尺条高度的3倍
        vertical_line_height = bar_height * 3  # 短竖线
        
        # 位置：图片底部
        bar_y = img_height - padding - 5
        
        # 比例尺条左右位置
        x1 = img_width - padding - scale_bar_pixels
        x2 = img_width - padding
        
        # 竖线从比例尺条向上延伸（短）
        line_top = bar_y - vertical_line_height
        line_bottom = bar_y + bar_height
        
        # 创建绘图对象
        draw = ImageDraw.Draw(img)
        
        # 绘制比例尺条（大红色）
        draw.rectangle([x1, bar_y, x2, bar_y + bar_height], fill=bar_color)
        
        # 绘制比例尺竖线（两端，大红色，短）
        # 左端竖线
        draw.line([(x1, line_top), (x1, line_bottom)], fill=bar_color, width=1)
        # 右端竖线
        draw.line([(x2, line_top), (x2, line_bottom)], fill=bar_color, width=1)
        
        # 绘制比例尺文字（放在线的上面）
        if scale_length_nm >= 1:
            if scale_length_nm >= 1000:
                text = f"{scale_length_nm/1000:.1f} μm"
            else:
                text = f"{int(scale_length_nm)} nm"
        else:
            text = f"{scale_length_nm:.1f} nm"
        
        # 尝试使用系统字体
        try:
            font = ImageFont.truetype("arial.ttf", 12)
        except:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
            except:
                font = ImageFont.load_default()
        
        # 绘制文字（在竖线顶端上方，居中）
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        # 文字位置：竖线顶端上方，居中
        text_x = x1 + (scale_bar_pixels - text_width) // 2
        text_y = line_top - text_height - 2
        
        # 确保文字不超出图片顶部
        if text_y < 2:
            text_y = 2
        
        draw.text((text_x, text_y), text, fill=bar_color, font=font)
        
        return img