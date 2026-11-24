# utils/batch_processor.py
import numpy as np
from typing import List, Callable, Generator, Tuple, Any, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from config import Config

class BatchProcessor:
    """批量处理器"""
    
    def __init__(self, batch_size: int = Config.BATCH_PROCESS_SIZE):
        self.batch_size = batch_size
        self.processed_count = 0
        self.total_count = 0
        self.start_time = None
    
    def process_batch(self, items: List[Any], process_func: Callable, 
                     **kwargs) -> List[Any]:
        """处理一批数据"""
        results = []
        for item in items:
            result = process_func(item, **kwargs)
            results.append(result)
        return results
    
    def process_all(self, items: List[Any], process_func: Callable, 
                   **kwargs) -> List[Any]:
        """处理所有数据"""
        self.total_count = len(items)
        self.processed_count = 0
        self.start_time = time.time()
        
        all_results = []
        
        for i in range(0, self.total_count, self.batch_size):
            batch = items[i:i + self.batch_size]
            batch_results = self.process_batch(batch, process_func, **kwargs)
            all_results.extend(batch_results)
            
            self.processed_count += len(batch)
            self._show_progress()
        
        return all_results
    
    def process_parallel(self, items: List[Any], process_func: Callable,
                        max_workers: int = Config.MAX_WORKERS,
                        **kwargs) -> List[Any]:
        """并行处理数据"""
        self.total_count = len(items)
        self.processed_count = 0
        self.start_time = time.time()
        
        results = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for item in items:
                future = executor.submit(process_func, item, **kwargs)
                futures.append(future)
            
            for i, future in enumerate(as_completed(futures)):
                result = future.result()
                results.append(result)
                self.processed_count += 1
                if i % 10 == 0:
                    self._show_progress()
        
        return results
    
    def _show_progress(self):
        """显示进度"""
        if self.total_count == 0:
            return
        
        elapsed = time.time() - self.start_time
        percent = (self.processed_count / self.total_count) * 100
        speed = self.processed_count / elapsed if elapsed > 0 else 0
        
        print(f"\r进度: {self.processed_count}/{self.total_count} ({percent:.1f}%) "
              f"速度: {speed:.1f} items/s", end="")
    
    def get_statistics(self) -> Dict:
        """获取处理统计"""
        elapsed = time.time() - self.start_time if self.start_time else 0
        return {
            'total': self.total_count,
            'processed': self.processed_count,
            'elapsed_time': elapsed,
            'speed': self.processed_count / elapsed if elapsed > 0 else 0
        }
    
    def create_generator(self, items: List[Any]) -> Generator:
        """创建生成器"""
        for i in range(0, len(items), self.batch_size):
            yield items[i:i + self.batch_size]