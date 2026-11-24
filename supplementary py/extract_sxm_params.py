import os
import re
import json
from pathlib import Path

def parse_sxm_file_full(file_path):
    """
    完整解析SXM文件，提取所有关键参数（只到:SCANIT_END:为止）
    """
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # 截取到:SCANIT_END:为止，后面的乱码不要
        end_marker = ':SCANIT_END:'
        if end_marker in content:
            content = content[:content.index(end_marker) + len(end_marker)]
        
        # 基础信息
        result = {
            'filename': os.path.basename(file_path),
            'filepath': str(file_path),
            'parameters': {}
        }
        
        # 定义需要提取的参数及其正则表达式
        patterns = {
            'NANONIS_VERSION': r':NANONIS_VERSION:\s*\n\s*([^\n]+)',
            'SCANIT_TYPE': r':SCANIT_TYPE:\s*\n\s*([^\n]+(?:\n\s*[^\n]+)*)',
            'REC_DATE': r':REC_DATE:\s*\n\s*([^\n]+)',
            'REC_TIME': r':REC_TIME:\s*\n\s*([^\n]+)',
            'REC_TEMP': r':REC_TEMP:\s*\n\s*([^\n]+)',
            'ACQ_TIME': r':ACQ_TIME:\s*\n\s*([^\n]+)',
            'SCAN_PIXELS': r':SCAN_PIXELS:\s*\n\s*([^\n]+)',
            'SCAN_FILE': r':SCAN_FILE:\s*\n\s*([^\n]+)',
            'SCAN_TIME': r':SCAN_TIME:\s*\n\s*([^\n]+(?:\n\s*[^\n]+)*)',
            'SCAN_RANGE': r':SCAN_RANGE:\s*\n\s*([^\n]+(?:\n\s*[^\n]+)*)',
            'SCAN_OFFSET': r':SCAN_OFFSET:\s*\n\s*([^\n]+(?:\n\s*[^\n]+)*)',
            'SCAN_ANGLE': r':SCAN_ANGLE:\s*\n\s*([^\n]+)',
            'SCAN_DIR': r':SCAN_DIR:\s*\n\s*([^\n]+)',
            'BIAS': r':BIAS:\s*\n\s*([^\n]+)',
            'Z_CONTROLLER': r':Z-CONTROLLER:\s*\n\s*([^\n]+)\n\s*([^\n]+)',
            'DATA_INFO': r':DATA_INFO:\s*\n\s*([^\n]+(?:\n\s*[^\n]+)*)',
        }
        
        # 提取每个参数
        for key, pattern in patterns.items():
            match = re.search(pattern, content, re.MULTILINE)
            if match:
                if key == 'Z_CONTROLLER':
                    # 特殊处理Z-CONTROLLER，包含表头和数据
                    header = match.group(1).strip()
                    data = match.group(2).strip()
                    
                    # 解析表头 - 使用制表符或多个空格分割
                    headers = re.split(r'\t+|\s{2,}', header)
                    data_parts = re.split(r'\t+|\s{2,}', data)
                    
                    # 如果分割后只有一个元素，尝试按单个空格分割
                    if len(headers) == 1:
                        headers = header.split()
                    if len(data_parts) == 1:
                        data_parts = data.split()
                    
                    # 创建Z-CONTROLLER字典
                    z_controller = {}
                    # 固定字段映射（根据你的文件格式）
                    field_mapping = {
                        'Name': 'name',
                        'on': 'on',
                        'Setpoint': 'setpoint',
                        'P-gain': 'p_gain',
                        'I-gain': 'i_gain',
                        'T-const': 't_const'
                    }
                    
                    for i, h in enumerate(headers):
                        h_clean = h.strip()
                        if i < len(data_parts):
                            if h_clean in field_mapping:
                                z_controller[field_mapping[h_clean]] = data_parts[i].strip()
                    
                    result['parameters']['Z_CONTROLLER'] = z_controller
                    
                elif key == 'DATA_INFO':
                    # 特殊处理DATA_INFO
                    data_lines = match.group(1).strip().split('\n')
                    data_info = []
                    
                    if data_lines:
                        # 第一行是表头
                        header_line = data_lines[0].strip()
                        # 使用制表符或多个空格分割
                        header_parts = re.split(r'\t+|\s{2,}', header_line)
                        if len(header_parts) == 1:
                            header_parts = header_line.split()
                        
                        # 处理数据行
                        for line in data_lines[1:]:
                            if line.strip():
                                data_parts = re.split(r'\t+|\s{2,}', line.strip())
                                if len(data_parts) == 1:
                                    data_parts = line.split()
                                
                                row_dict = {}
                                for i, h in enumerate(header_parts):
                                    if i < len(data_parts):
                                        h_clean = h.strip().lower()
                                        row_dict[h_clean] = data_parts[i].strip()
                                data_info.append(row_dict)
                    
                    result['parameters']['DATA_INFO'] = data_info
                    
                else:
                    # 普通参数，直接保存
                    value = match.group(1).strip()
                    # 清理多余的空白
                    value = re.sub(r'\s+', ' ', value)
                    result['parameters'][key] = value
        
        return result
        
    except Exception as e:
        print(f"解析 {file_path} 时出错: {e}")
        return None

def process_single_sxm_file(sxm_file_path, output_dir):
    """
    处理单个SXM文件，生成对应的JSON文件
    """
    result = parse_sxm_file_full(sxm_file_path)
    
    if not result:
        print(f"  ✗ 解析失败: {sxm_file_path.name}")
        return False
    
    # 确保输出目录存在
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保持文件名一致
    json_filename = sxm_file_path.stem + '.json'
    json_path = output_dir / json_filename
    
    try:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"  ✓ 生成JSON: {json_filename}")
        return True
    except Exception as e:
        print(f"  ✗ 保存JSON失败: {e}")
        return False

def process_all_sxm_files(source_dir, output_dir):
    """
    批量处理所有SXM文件
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    
    if not source_dir.exists():
        print(f"❌ 源文件夹不存在: {source_dir}")
        return 0
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找所有.sxm文件
    sxm_files = set()
    sxm_files.update(source_dir.glob('*.sxm'))
    sxm_files.update(source_dir.glob('*.SXM'))
    sxm_files.update(source_dir.glob('*.Sxm'))
    sxm_files.update(source_dir.glob('*.sXM'))
    sxm_files = sorted(list(sxm_files))
    
    if not sxm_files:
        print(f"❌ 在 {source_dir} 中未找到 .sxm 文件")
        return 0
    
    print(f"✅ 找到 {len(sxm_files)} 个SXM文件")
    print(f"📁 输出目录: {output_dir}")
    print("="*60)
    
    success_count = 0
    for idx, sxm_file in enumerate(sxm_files, 1):
        print(f"\n[{idx}/{len(sxm_files)}] 处理: {sxm_file.name}")
        if process_single_sxm_file(sxm_file, output_dir):
            success_count += 1
    
    print("\n" + "="*60)
    print(f"✅ 处理完成! 成功生成 {success_count}/{len(sxm_files)} 个JSON文件")
    
    return success_count

def get_folder_path(prompt):
    """
    获取文件夹路径（命令行方式）
    """
    print(f"\n{prompt}")
    print("提示: 可以直接拖拽文件夹到命令行窗口")
    print("或输入文件夹路径 (例如: D:/Data/20210802)")
    
    while True:
        path_input = input("请输入路径: ").strip()
        
        # 移除引号
        path_input = path_input.strip('"').strip("'")
        
        # 转换反斜杠为正斜杠
        path_input = path_input.replace('\\', '/')
        
        if os.path.exists(path_input):
            return path_input
        else:
            print(f"❌ 路径不存在: {path_input}")
            print("请重新输入")

def main():
    print("="*60)
    print("🔧 SXM文件批量转JSON工具")
    print("="*60)
    
    # 选择源文件夹
    source_folder = get_folder_path("请选择包含SXM文件的源文件夹:")
    
    if not source_folder:
        print("❌ 未选择源文件夹")
        input("\n按Enter键退出...")
        return
    
    print(f"\n✅ 源文件夹: {source_folder}")
    
    # 选择输出文件夹
    print("\n选择JSON输出文件夹:")
    print("  1. 与源文件夹相同 (在SXM文件同目录生成JSON)")
    print("  2. 选择其他文件夹")
    
    output_choice = input("请选择 (1/2): ").strip()
    
    if output_choice == '2':
        output_folder = get_folder_path("请选择JSON文件输出文件夹:")
        if not output_folder:
            print("❌ 未选择输出文件夹")
            input("\n按Enter键退出...")
            return
    else:
        output_folder = source_folder
    
    print(f"\n✅ 输出文件夹: {output_folder}")
    
    # 处理文件
    process_all_sxm_files(source_folder, output_folder)
    
    input("\n按Enter键退出...")

if __name__ == "__main__":
    main()