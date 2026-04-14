import os
import json
import torch
import logging
import psutil
try:
    import GPUtil
except Exception:
    GPUtil = None
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from pathlib import Path
import time
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

console = Console()

@dataclass
class ModelConfig:
    """모델 설정을 위한 데이터 클래스"""
    model_name: str
    model_id: str
    max_length: int = 2048
    batch_size: int = 4
    learning_rate: float = 2e-5
    num_epochs: int = 3
    warmup_steps: int = 500
    save_steps: int = 1000
    eval_steps: int = 500
    gradient_accumulation_steps: int = 1
    fp16: bool = True
    bf16: bool = False
    use_lora: bool = True
    use_qlora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    gradient_checkpointing: bool = False
    logging_steps: int = 50
    logging_first_step: bool = False
    objective: str = "causal_lm"

class SystemMonitor:
    """시스템 리소스 모니터링 클래스"""
    
    @staticmethod
    def get_gpu_info():
        """GPU 정보 반환"""
        try:
            if GPUtil is None:
                return []
            gpus = GPUtil.getGPUs()
            gpu_info = []
            for gpu in gpus:
                gpu_info.append({
                    'id': gpu.id,
                    'name': gpu.name,
                    'memory_total': f"{gpu.memoryTotal}MB",
                    'memory_used': f"{gpu.memoryUsed}MB",
                    'memory_free': f"{gpu.memoryFree}MB",
                    'utilization': f"{gpu.load*100:.1f}%",
                    'temperature': f"{gpu.temperature}°C"
                })
            return gpu_info
        except:
            return []
    
    @staticmethod
    def get_cpu_memory_info():
        """CPU 및 메모리 정보 반환"""
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        return {
            'cpu_usage': f"{cpu_percent:.1f}%",
            'memory_total': f"{memory.total / (1024**3):.1f}GB",
            'memory_used': f"{memory.used / (1024**3):.1f}GB",
            'memory_available': f"{memory.available / (1024**3):.1f}GB",
            'memory_percent': f"{memory.percent:.1f}%"
        }
    
    @staticmethod
    def print_system_info():
        """시스템 정보를 예쁘게 출력"""
        table = Table(title="시스템 리소스 정보")
        table.add_column("구분", style="cyan")
        table.add_column("정보", style="green")
        
        # CPU/Memory 정보
        sys_info = SystemMonitor.get_cpu_memory_info()
        table.add_row("CPU 사용률", sys_info['cpu_usage'])
        table.add_row("메모리 사용률", sys_info['memory_percent'])
        table.add_row("사용 가능 메모리", sys_info['memory_available'])
        
        # GPU 정보
        gpu_info = SystemMonitor.get_gpu_info()
        if gpu_info:
            for i, gpu in enumerate(gpu_info):
                table.add_row(f"GPU {i} ({gpu['name']})", 
                            f"사용률: {gpu['utilization']}, 메모리: {gpu['memory_used']}/{gpu['memory_total']}")
        else:
            table.add_row("GPU", "사용 불가")
        
        console.print(table)

class DatasetHandler:
    """데이터셋 처리를 위한 클래스"""
    
    @staticmethod
    def load_jsonl(file_path: str) -> List[Dict]:
        """JSONL 파일 로드"""
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
        return data
    
    @staticmethod
    def save_jsonl(data: List[Dict], file_path: str):
        """JSONL 파일 저장"""
        with open(file_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    @staticmethod
    def create_sample_dataset(output_path: str, num_samples: int = 1000):
        """샘플 데이터셋 생성"""
        sample_data = []
        for i in range(num_samples):
            sample_data.append({
                "instruction": f"다음 질문에 답해주세요: 질문 {i+1}",
                "input": f"이것은 {i+1}번째 입력 텍스트입니다.",
                "output": f"이것은 {i+1}번째 출력 텍스트입니다. 상세한 답변을 제공합니다."
            })
        
        DatasetHandler.save_jsonl(sample_data, output_path)
        console.print(f"[green]샘플 데이터셋이 생성되었습니다: {output_path}[/green]")

class TrainingLogger:
    """학습 로깅을 위한 클래스"""
    
    def __init__(self, log_dir: str, model_name: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 로그 파일 설정
        log_file = self.log_dir / f"{model_name}_{int(time.time())}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(model_name)
    
    def log_training_start(self, config: Dict[str, Any]):
        """학습 시작 로그"""
        self.logger.info(f"학습 시작: {config}")
        
    def log_epoch_start(self, epoch: int, total_epochs: int):
        """에포크 시작 로그"""
        self.logger.info(f"에포크 {epoch+1}/{total_epochs} 시작")
        
    def log_step(self, step: int, loss: float, learning_rate: float):
        """스텝별 로그"""
        self.logger.info(f"Step {step} - Loss: {loss:.4f}, LR: {learning_rate:.2e}")
        
    def log_evaluation(self, metrics: Dict[str, float]):
        """평가 결과 로그"""
        self.logger.info(f"평가 결과: {metrics}")
        
    def log_training_complete(self, total_time: float):
        """학습 완료 로그"""
        self.logger.info(f"학습 완료. 총 소요 시간: {total_time:.2f}초")

def setup_device():
    """디바이스 설정"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        console.print(f"[green]CUDA 사용 가능: {torch.cuda.get_device_name()}[/green]")
    else:
        device = torch.device("cpu")
        console.print("[yellow]CPU 모드로 실행됩니다[/yellow]")
    
    return device

def save_config(config: Dict[str, Any], save_path: str):
    """설정을 JSON 파일로 저장"""
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

def load_config(config_path: str) -> Dict[str, Any]:
    """JSON 설정 파일 로드"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def format_time(seconds: float) -> str:
    """시간을 읽기 쉬운 형태로 포맷"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}시간 {minutes}분 {seconds}초"
    elif minutes > 0:
        return f"{minutes}분 {seconds}초"
    else:
        return f"{seconds}초" 