#!/usr/bin/env python3
"""
LLama-3.2-3B-Instruct 모델 파인튜닝 스크립트
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from utils.common import ModelConfig, SystemMonitor, DatasetHandler, console
from utils.trainer import BaseTrainer
import argparse
from pathlib import Path

# meta-llama/Llama-3.2-3B-Instruct

def create_llama_config(mode="finetune"):
    """Llama 모델 설정 생성"""
    return ModelConfig(
        model_name="llama3.2-3b",
        model_id="meta-llama/Llama-3.2-3B",  # Base 모델로 변경 (Instruct 제거)
        max_length=3072,
        batch_size=8,
        learning_rate=3e-5,  # Learning rate 감소 (1.2e-4 → 3e-5)
        num_epochs=8,
        warmup_steps=400,
        save_steps=200,
        eval_steps=200,
        gradient_accumulation_steps=4,
        fp16=False,
        bf16=True,
        use_lora=False,
        use_qlora=False,
        gradient_checkpointing=True,
        logging_steps=1,
        logging_first_step=True,
        objective="causal_lm",
    )

def main():
    parser = argparse.ArgumentParser(description="Llama-3.2-3B-Instruct 모델 QLoRA 파인튜닝")
    parser.add_argument("--data_path", type=str, required=True,
                       help="학습 데이터 경로 (JSONL 형식)")
    parser.add_argument("--output_dir", type=str, 
                       default="/home/jbyou/web_corpus_analysis/전이실험/checkpoints/llama3.2-3b",
                       help="모델 저장 경로")
    parser.add_argument("--create_sample_data", action="store_true",
                       help="샘플 데이터 생성")
    parser.add_argument("--sample_size", type=int, default=1000,
                       help="생성할 샘플 데이터 크기")
    parser.add_argument("--use_lora", action="store_true",
                       help="LoRA 파인튜닝 사용")
    parser.add_argument("--use_qlora", action="store_true",
                        help="QLoRA(4-bit) 사용")
    parser.add_argument("--objective", type=str, choices=["causal_lm", "instruction_tuning"], default=None,
                        help="학습 Objective 설정")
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
    parser.add_argument("--max_length", type=int, default=None,
                        help="토큰 max_length 덮어쓰기")
    parser.add_argument("--logging_steps", type=int, default=None,
                        help="로스 로깅 간격")
    
    args = parser.parse_args()
    
    # 시작 메시지 제거
    
    # 시스템 정보 출력
    SystemMonitor.print_system_info()
    
    # 샘플 데이터 생성 (필요한 경우)
    if args.create_sample_data:
        console.print(f"[yellow]파인튜닝용 샘플 데이터 생성 중...[/yellow]")
        DatasetHandler.create_sample_dataset(args.data_path, args.sample_size)
    
    # 모델 설정
    config = create_llama_config()
    if args.use_lora:
        config.use_lora = True
        config.use_qlora = args.use_qlora
        if config.use_qlora:
            config.bf16 = False
            config.fp16 = True
        else:
            config.bf16 = True
            config.fp16 = False
    if args.objective is not None:
        config.objective = args.objective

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
    if args.max_length is not None:
        config.max_length = args.max_length
    if args.logging_steps is not None:
        config.logging_steps = args.logging_steps
        config.logging_first_step = True
    
    # 학습 실행
    trainer = BaseTrainer(config, args.data_path, args.output_dir, mode="finetune")
    console.print(f"[cyan]LoRA 사용: {config.use_lora}, QLoRA: {config.use_qlora}, Objective: {config.objective}[/cyan]")
    
    try:
        trainer.train()
        console.print(f"[bold green]Llama-3.2-3B-Instruct QLoRA 파인튜닝 완료![/bold green]")
        console.print(f"[green]모델 저장 위치: {args.output_dir}[/green]")
        
    except Exception as e:
        console.print(f"[bold red]학습 중 오류 발생: {str(e)}[/bold red]")
        raise

if __name__ == "__main__":
    main() 