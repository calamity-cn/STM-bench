import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import shutil
from pathlib import Path

class FileRenamerApp:
    def __init__(self, root):
        self.root = root
        root.title("SXM文件批量重命名工具")
        root.geometry("750x550")
        root.resizable(True, True)
        
        # 存储选中的文件夹A
        self.selected_folders = []
        
        # 创建界面
        self.create_widgets()
        
    def create_widgets(self):
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # 标题
        title_label = ttk.Label(main_frame, text="SXM文件批量重命名工具", font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, pady=10)
        
        # 选择文件夹部分
        select_frame = ttk.Frame(main_frame)
        select_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)
        select_frame.columnconfigure(1, weight=1)
        
        ttk.Label(select_frame, text="选择文件夹A：").grid(row=0, column=0, padx=5, sticky=tk.W)
        
        self.select_btn = ttk.Button(select_frame, text="添加文件夹", command=self.select_folders)
        self.select_btn.grid(row=0, column=1, padx=5, sticky=tk.W)
        
        self.clear_btn = ttk.Button(select_frame, text="清空列表", command=self.clear_folders)
        self.clear_btn.grid(row=0, column=2, padx=5, sticky=tk.W)
        
        # 文件夹列表
        list_frame = ttk.Frame(main_frame)
        list_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        
        # 列表和滚动条
        list_scroll = ttk.Scrollbar(list_frame)
        list_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        self.folder_listbox = tk.Listbox(list_frame, yscrollcommand=list_scroll.set, height=8, 
                                         selectmode=tk.EXTENDED)
        self.folder_listbox.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        list_scroll.config(command=self.folder_listbox.yview)
        
        # 右键菜单
        self.context_menu = tk.Menu(self.folder_listbox, tearoff=0)
        self.context_menu.add_command(label="移除选中", command=self.remove_selected_folders)
        self.folder_listbox.bind("<Button-3>", self.show_context_menu)
        
        # 显示选中的文件夹数量
        self.count_label = ttk.Label(main_frame, text="已选择 0 个文件夹")
        self.count_label.grid(row=3, column=0, pady=5)
        
        # 目标文件夹选择
        dest_frame = ttk.Frame(main_frame)
        dest_frame.grid(row=4, column=0, sticky=(tk.W, tk.E), pady=10)
        dest_frame.columnconfigure(1, weight=1)
        
        ttk.Label(dest_frame, text="目标保存位置：").grid(row=0, column=0, padx=5, sticky=tk.W)
        
        self.dest_path_var = tk.StringVar()
        self.dest_entry = ttk.Entry(dest_frame, textvariable=self.dest_path_var, state='readonly')
        self.dest_entry.grid(row=0, column=1, padx=5, sticky=(tk.W, tk.E))
        
        self.dest_btn = ttk.Button(dest_frame, text="选择目标文件夹", command=self.select_destination)
        self.dest_btn.grid(row=0, column=2, padx=5)
        
        # 执行按钮和进度条
        action_frame = ttk.Frame(main_frame)
        action_frame.grid(row=5, column=0, pady=10)
        
        self.process_btn = ttk.Button(action_frame, text="开始处理", command=self.process_files, state='disabled')
        self.process_btn.grid(row=0, column=0, padx=5)
        
        self.progress = ttk.Progressbar(action_frame, length=350, mode='determinate')
        self.progress.grid(row=0, column=1, padx=10)
        
        # 状态标签
        self.status_label = ttk.Label(main_frame, text="就绪", foreground='gray')
        self.status_label.grid(row=6, column=0, pady=5)
        
        # 提示信息
        info_frame = ttk.Frame(main_frame)
        info_frame.grid(row=7, column=0, pady=10)
        info_label = ttk.Label(info_frame, text="使用说明：\n"
                                                "1. 点击'添加文件夹'选择一个大文件夹A\n"
                                                "2. 文件夹结构：A → B → C → D → SXM文件\n"
                                                "3. 程序会自动提取C和D文件夹的名称\n"
                                                "4. 文件将重命名为：'C名称-D名称-原文件名.sxm'\n"
                                                "5. 可以添加多个大文件夹A，列表中支持Shift/Ctrl多选操作",
                              foreground='gray', justify='left')
        info_label.grid(row=0, column=0)
        
    def select_folders(self):
        """选择文件夹"""
        folder = filedialog.askdirectory(title="请选择一个大文件夹A")
        if folder:
            if folder not in self.selected_folders:
                self.selected_folders.append(folder)
                self.folder_listbox.insert(tk.END, folder)
                self.update_count()
                self.check_ready()
                
                # 询问是否继续添加
                if messagebox.askyesno("继续添加", "是否继续添加其他大文件夹？\n点击'是'继续，'否'结束选择"):
                    self.select_folders()
            else:
                messagebox.showinfo("提示", f"文件夹 '{folder}' 已经在列表中了")
                if messagebox.askyesno("继续添加", "是否继续添加其他大文件夹？\n点击'是'继续，'否'结束选择"):
                    self.select_folders()
            
    def remove_selected_folders(self):
        """移除选中的文件夹"""
        selection = self.folder_listbox.curselection()
        if selection:
            for index in reversed(selection):
                folder = self.folder_listbox.get(index)
                self.folder_listbox.delete(index)
                self.selected_folders.remove(folder)
            self.update_count()
            self.check_ready()
    
    def show_context_menu(self, event):
        """显示右键菜单"""
        self.context_menu.post(event.x_root, event.y_root)
        
    def clear_folders(self):
        """清空文件夹列表"""
        self.selected_folders.clear()
        self.folder_listbox.delete(0, tk.END)
        self.update_count()
        self.check_ready()
        
    def update_count(self):
        """更新文件夹数量显示"""
        self.count_label.config(text=f"已选择 {len(self.selected_folders)} 个大文件夹")
        
    def select_destination(self):
        """选择目标文件夹"""
        dest_folder = filedialog.askdirectory(title="请选择目标保存位置")
        if dest_folder:
            self.dest_path_var.set(dest_folder)
            self.check_ready()
            
    def check_ready(self):
        """检查是否满足开始处理的条件"""
        if self.selected_folders and self.dest_path_var.get():
            self.process_btn.config(state='normal')
        else:
            self.process_btn.config(state='disabled')
            
    def process_files(self):
        """处理文件"""
        if not self.selected_folders or not self.dest_path_var.get():
            return
            
        dest_base = self.dest_path_var.get()
        
        # 统计总文件数
        file_list = []
        
        self.status_label.config(text="正在扫描文件...", foreground='blue')
        self.root.update()
        
        # 扫描所有文件
        for folder_a in self.selected_folders:
            # 遍历文件夹A下的所有内容
            for root, dirs, files in os.walk(folder_a):
                # 获取当前文件夹相对于文件夹A的路径
                rel_path = os.path.relpath(root, folder_a)
                
                # 如果当前路径就是文件夹A本身，跳过
                if rel_path == '.':
                    continue
                
                # 获取路径的各个部分
                path_parts = rel_path.split(os.sep)
                
                # 检查是否符合 A → B → C → D 的结构
                # path_parts[0] = B, path_parts[1] = C, path_parts[2] = D
                if len(path_parts) >= 3:
                    # 文件夹C名称（第二层）
                    folder_c_name = path_parts[1]
                    # 文件夹D名称（第三层，也是当前文件夹）
                    folder_d_name = path_parts[-1]
                    
                    # 查找.sxm文件
                    for file in files:
                        if file.lower().endswith('.sxm'):
                            source_path = os.path.join(root, file)
                            file_name_without_ext = os.path.splitext(file)[0]
                            
                            # 构造新文件名：C名称-D名称-原文件名.sxm
                            new_name = f"{folder_c_name}-{folder_d_name}-{file_name_without_ext}.sxm"
                            
                            # 确保文件名合法
                            new_name = self.sanitize_filename(new_name)
                            
                            dest_path = os.path.join(dest_base, new_name)
                            
                            # 处理重名
                            counter = 1
                            original_dest = dest_path
                            while os.path.exists(dest_path):
                                name_without_ext = os.path.splitext(original_dest)[0]
                                dest_path = f"{name_without_ext}_{counter}.sxm"
                                counter += 1
                            
                            file_list.append((source_path, dest_path))
        
        if not file_list:
            self.status_label.config(text="未找到任何.sxm文件", foreground='red')
            messagebox.showinfo("提示", "未找到任何.sxm文件")
            return
        
        # 开始复制文件
        self.progress['maximum'] = len(file_list)
        self.progress['value'] = 0
        
        success_count = 0
        fail_count = 0
        
        for i, (src, dst) in enumerate(file_list):
            try:
                shutil.copy2(src, dst)
                success_count += 1
            except Exception as e:
                fail_count += 1
                print(f"复制失败: {src} -> {dst}, 错误: {e}")
            
            self.progress['value'] = i + 1
            self.status_label.config(text=f"正在处理... {i+1}/{len(file_list)}", foreground='blue')
            self.root.update()
        
        # 完成
        self.status_label.config(text=f"完成！成功复制 {success_count} 个文件，失败 {fail_count} 个", 
                                foreground='green' if fail_count == 0 else 'orange')
        self.progress['value'] = 0
        
        if fail_count == 0:
            messagebox.showinfo("完成", f"成功复制 {success_count} 个文件到目标文件夹！")
        else:
            messagebox.showwarning("部分失败", f"成功复制 {success_count} 个文件，{fail_count} 个文件复制失败")
        
        self.process_btn.config(state='disabled')
        
    def sanitize_filename(self, filename):
        """清理文件名中的非法字符"""
        illegal_chars = '<>:"/\\|?*'
        for char in illegal_chars:
            filename = filename.replace(char, '_')
        return filename

def main():
    root = tk.Tk()
    app = FileRenamerApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()