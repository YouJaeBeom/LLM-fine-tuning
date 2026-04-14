#!/usr/bin/env python3
"""
Phi-4-mini-instruct 모델 파인튜닝 스크립트
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from utils.common import ModelConfig, SystemMonitor, DatasetHandler, console
from utils.trainer import BaseTrainer
import argparse
from pathlib import Path

# microsoft/Phi-4-mini-instruct ==> microsoft/Phi-3.5-mini-instruct
def create_phi_config(mode="finetune"):
    """Phi 모델 설정 생성"""
    return ModelConfig(
        model_name="phi4-mini",
        model_id="microsoft/Phi-3.5-mini-instruct",
        max_length=1024,
        batch_size=12,
        learning_rate=1e-4,
        num_epochs=3,
        warmup_steps=300,
        save_steps=500,
        eval_steps=250,
        gradient_accumulation_steps=2,
        fp16=False,
        bf16=True,
        use_lora=False,
        gradient_checkpointing=True
    )

def main():
    parser = argparse.ArgumentParser(description="Phi-4-mini 모델 QLoRA 파인튜닝")
    parser.add_argument("--data_path", type=str, required=True,
                       help="학습 데이터 경로 (JSONL 형식)")
    parser.add_argument("--output_dir", type=str, 
                       default="/home/jbyou/web_corpus_analysis/전이실험/checkpoints/phi4-mini",
                       help="모델 저장 경로")
    parser.add_argument("--create_sample_data", action="store_true",
                       help="샘플 데이터 생성")
    parser.add_argument("--sample_size", type=int, default=1000,
                       help="생성할 샘플 데이터 크기")
    parser.add_argument("--use_lora", action="store_true",
                       help="LoRA 파인튜닝 사용")
    
    args = parser.parse_args()
    
    mode_str = "QLoRA" if args.use_lora else "Full"
    console.print(f"[bold blue]Phi-4-mini 모델 {mode_str} 파인튜닝 시작[/bold blue]")
    
    # 시스템 정보 출력
    SystemMonitor.print_system_info()
    
    # 샘플 데이터 생성 (필요한 경우)
    if args.create_sample_data:
        console.print(f"[yellow]파인튜닝용 샘플 데이터 생성 중...[/yellow]")
        DatasetHandler.create_sample_dataset(args.data_path, args.sample_size)
    
    # 모델 설정
    config = create_phi_config()
    if args.use_lora:
        config.use_lora = True
        config.bf16 = False
        config.fp16 = True
        config.batch_size = 6
        config.gradient_accumulation_steps = 4
    
    # 학습 실행
    trainer = BaseTrainer(config, args.data_path, args.output_dir, mode="finetune")
    
    try:
        trainer.train()
        console.print(f"[bold green]Phi-4-mini QLoRA 파인튜닝 완료![/bold green]")
        console.print(f"[green]모델 저장 위치: {args.output_dir}[/green]")
        
    except Exception as e:
        console.print(f"[bold red]학습 중 오류 발생: {str(e)}[/bold red]")
        raise

if __name__ == "__main__":
    main() 