#!/usr/bin/env python3
"""
Qwen3-4B 모델 파인튜닝 스크립트
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from utils.common import ModelConfig, SystemMonitor, DatasetHandler, console
from utils.trainer import BaseTrainer
import argparse
from pathlib import Path

# Qwen/Qwen3-4B
def create_qwen_config(mode="finetune", logging_steps=1):
    """Qwen 모델 설정 생성"""
    return ModelConfig(
        model_name="qwen3-4b",
        model_id="Qwen/Qwen3-4B",
        max_length=1024,
        batch_size=8,  # Llama와 동일
        learning_rate=3e-5,  # Llama와 동일
        num_epochs=6,  # Llama와 동일
        warmup_steps=300,  # Llama와 동일
        save_steps=50,  # Llama와 동일
        eval_steps=50,  # Llama와 동일
        gradient_accumulation_steps=4,  # Llama와 동일
        fp16=False,
        bf16=True,
        use_lora=False,
        gradient_checkpointing=True,
        logging_steps=logging_steps,
        objective="causal_lm"
    )

def main():
    parser = argparse.ArgumentParser(description="Qwen3-4B 모델 QLoRA 파인튜닝")
    parser.add_argument("--data_path", type=str, required=True,
                       help="학습 데이터 경로 (JSONL 형식)")
    parser.add_argument("--output_dir", type=str, 
                       default="/home/jbyou/web_corpus_analysis/전이실험/checkpoints/qwen3-4b",
                       help="모델 저장 경로")
    parser.add_argument("--create_sample_data", action="store_true",
                       help="샘플 데이터 생성")
    parser.add_argument("--sample_size", type=int, default=1000,
                       help="생성할 샘플 데이터 크기")
    parser.add_argument("--use_lora", action="store_true",
                       help="LoRA 파인튜닝 사용")
    parser.add_argument("--logging_steps", type=int, default=1,
                       help="로깅 간격 (기본값: 1)")
    parser.add_argument("--num_epochs", type=int, default=None,
                       help="학습 epoch 수를 덮어씁니다")
    parser.add_argument("--learning_rate", type=float, default=None,
                       help="학습률을 덮어씁니다")
    parser.add_argument("--batch_size", type=int, default=None,
                       help="배치 크기를 덮어씁니다")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None,
                       help="Gradient Accumulation step 수 덮어쓰기")
    parser.add_argument("--warmup_steps", type=int, default=None,
                       help="워밍업 step 수 덮어쓰기")
    parser.add_argument("--save_steps", type=int, default=None,
                       help="모델 저장 step 간격 덮어쓰기")
    parser.add_argument("--eval_steps", type=int, default=None,
                       help="평가 step 간격 덮어쓰기")
    
    args = parser.parse_args()
    
    mode_str = "QLoRA" if args.use_lora else "Full"
    console.print(f"[bold blue]Qwen3-4B 모델 {mode_str} 파인튜닝 시작[/bold blue]")
    
    # 시스템 정보 출력
    SystemMonitor.print_system_info()
    
    # 샘플 데이터 생성 (필요한 경우)
    if args.create_sample_data:
        console.print(f"[yellow]파인튜닝용 샘플 데이터 생성 중...[/yellow]")
        DatasetHandler.create_sample_dataset(args.data_path, args.sample_size)
    
    # 모델 설정
    config = create_qwen_config(logging_steps=args.logging_steps)
    if args.use_lora:
        config.use_lora = True
        config.bf16 = False
        config.fp16 = True
    
    # 하이퍼파라미터 덮어쓰기
    if args.num_epochs is not None:
        config.num_epochs = args.num_epochs
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.gradient_accumulation_steps is not None:
        config.gradient_accumulation_steps = args.gradient_accumulation_steps
    if args.warmup_steps is not None:
        config.warmup_steps = args.warmup_steps
    if args.save_steps is not None:
        config.save_steps = args.save_steps
    if args.eval_steps is not None:
        config.eval_steps = args.eval_steps
    
    # 학습 실행
    trainer = BaseTrainer(config, args.data_path, args.output_dir, mode="finetune")
    
    try:
        trainer.train()
        console.print(f"[bold green]Qwen3-4B QLoRA 파인튜닝 완료![/bold green]")
        console.print(f"[green]모델 저장 위치: {args.output_dir}[/green]")
        
    except Exception as e:
        console.print(f"[bold red]학습 중 오류 발생: {str(e)}[/bold red]")
        raise

if __name__ == "__main__":
    main() 