import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup,
    BitsAndBytesConfig,
    TrainerCallback,
    EarlyStoppingCallback,
)
try:
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
except Exception:
    LoraConfig = None
    get_peft_model = None
    TaskType = None
    prepare_model_for_kbit_training = None
from datasets import Dataset as HFDataset
import time
from typing import Dict, List, Any, Optional
import json
from pathlib import Path
import numpy as np
from .common import ModelConfig, TrainingLogger, console, format_time


class ConsoleLoggingCallback(TrainerCallback):
    """학습/평가 지표를 콘솔로 출력"""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return

        if not any(key in logs for key in ("loss", "eval_loss")):
            return

        interesting_keys = ("step", "epoch", "loss", "eval_loss", "grad_norm", "learning_rate")
        normalized: Dict[str, Any] = {}
        for key in interesting_keys:
            if key not in logs:
                continue
            value = logs[key]
            if isinstance(value, (np.generic,)):
                value = value.item()
            normalized[key] = value

        if normalized:
            console.print(
                f"[cyan]로그[/cyan] {json.dumps(normalized, ensure_ascii=False)}",
                highlight=False,
            )

class UnsupervisedDataset(Dataset):
    """비지도 학습을 위한 데이터셋 클래스 (자연스러운 텍스트 학습)"""
    
    def __init__(self, texts: List[str], tokenizer, max_length: int = 1024):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        # 텍스트를 자연스럽게 학습할 수 있도록 처리
        for text in texts:
            if len(text.strip()) < 20:  # 너무 짧은 텍스트 제외
                continue
                
            # 토큰화
            tokens = tokenizer.encode(text, add_special_tokens=True, truncation=True, max_length=max_length)
            
            if len(tokens) >= 10:  # 최소 길이 확보
                self.examples.append({
                    'input_ids': tokens,
                    'attention_mask': [1] * len(tokens)
                })
        
        console.print(f"[green]총 {len(self.examples)}개의 학습 샘플 준비[/green]")
        
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        return self.examples[idx]

class BaseTrainer:
    """기본 학습 클래스"""
    
    def __init__(self, config: ModelConfig, data_path: str, output_dir: str, mode: str = "finetune"):
        self.config = config
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode  # "finetune" (비지도 학습)
        
        # 로거 초기화
        self.logger = TrainingLogger(
            log_dir=str(self.output_dir / "logs"),
            model_name=config.model_name
        )
        
        # 디바이스 설정
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        console.print(f"[green]사용 디바이스: {self.device}[/green]")
        
        # 모델과 토크나이저 초기화
        self.tokenizer = None
        self.model = None
        self.train_dataset = None
        self.eval_dataset = None
        
    def load_model_and_tokenizer(self):
        """모델과 토크나이저 로드 (QLoRA 지원)"""
        console.print(f"[yellow]모델 로딩 중: {self.config.model_id}[/yellow]")
        
        # 토크나이저 로드
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            trust_remote_code=True,
            padding_side="right"
        )
        
        # 패딩 토큰 설정
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # QLoRA를 위한 4-bit 양자화 설정
        if self.config.use_lora:
            # QLoRA 모드 (메시지 제거)
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )
            
            # 모델 로드 (4-bit 양자화)
            # Phi-4-mini의 경우 flash-attn 없이 작동하도록 설정
            model_kwargs = {
                "quantization_config": bnb_config,
                "device_map": "auto",
                "trust_remote_code": True
            }
            
            # Phi 모델의 경우 attention 구현을 eager로 설정 (flash-attn 없이)
            if "phi" in self.config.model_id.lower():
                model_kwargs["attn_implementation"] = "eager"
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                **model_kwargs
            )
            
            # QLoRA를 위한 모델 준비
            if prepare_model_for_kbit_training is None:
                raise ImportError("peft가 필요합니다. use_lora=False로 설정하거나 peft를 설치하세요.")
            self.model = prepare_model_for_kbit_training(self.model)
            self._apply_lora()
            
        else:
            # 일반 모드
            model_kwargs = {
                "torch_dtype": torch.bfloat16 if self.config.bf16 else (torch.float16 if self.config.fp16 else torch.float32),
                "device_map": "auto",
                "trust_remote_code": True
            }
            
            # Phi 모델의 경우 attention 구현을 eager로 설정
            if "phi" in self.config.model_id.lower():
                model_kwargs["attn_implementation"] = "eager"
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                **model_kwargs
            )
            
        console.print(f"[green]모델 로딩 완료[/green]")
        
    def _apply_lora(self):
        """LoRA 어댑터 적용 (메시지 제거)"""
        if LoraConfig is None or get_peft_model is None or TaskType is None:
            raise ImportError("peft가 필요합니다. use_lora=False로 설정하거나 peft를 설치하세요.")

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", 
                          "gate_proj", "up_proj", "down_proj"],
            bias="none"
        )
        
        self.model = get_peft_model(self.model, lora_config)
        
    def load_dataset(self):
        """데이터셋 로드 (비지도 학습용)"""
        console.print(f"[yellow]데이터셋 로딩 중: {self.data_path}[/yellow]")
        
        # JSONL 파일 읽기
        texts = []
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    if 'text' in data:
                        texts.append(data['text'])
                    elif 'content' in data:
                        texts.append(data['content'])
                    else:
                        # 다른 필드명도 시도
                        for key in data.keys():
                            if isinstance(data[key], str) and len(data[key]) > 20:
                                texts.append(data[key])
                                break
                except json.JSONDecodeError:
                    continue
        
        if not texts:
            raise ValueError(f"데이터 파일에서 텍스트를 찾을 수 없습니다: {self.data_path}")
        
        console.print(f"[green]총 {len(texts)}개의 텍스트 로드됨[/green]")
        
        # 데이터셋 분할 (90% 학습, 10% 검증)
        split_idx = int(len(texts) * 0.9)
        train_texts = texts[:split_idx]
        eval_texts = texts[split_idx:] if len(texts) > 10 else texts[:min(10, len(texts))]
        
        # 데이터셋 생성
        self.train_dataset = UnsupervisedDataset(
            train_texts, self.tokenizer, self.config.max_length
        )
        self.eval_dataset = UnsupervisedDataset(
            eval_texts, self.tokenizer, self.config.max_length
        )
        
        console.print(f"[green]학습 데이터: {len(self.train_dataset)}개, 검증 데이터: {len(self.eval_dataset)}개[/green]")
        
    def setup_training_args(self):
        """학습 인자 설정"""
        objective = getattr(self.config, "objective", "causal_lm")
        is_causal_lm = objective == "causal_lm"
        
        # Causal LM 모드에서도 Early Stopping을 위해 평가 활성화
        if is_causal_lm:
            eval_strategy = "steps"
            eval_steps = self.config.save_steps
            load_best_model_at_end = True
            metric_for_best_model = "eval_loss"
        else:
            eval_strategy = "steps"
            eval_steps = self.config.eval_steps
            load_best_model_at_end = True
            metric_for_best_model = "eval_loss"
        
        return TrainingArguments(
            output_dir=str(self.output_dir),
            overwrite_output_dir=True,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            logging_steps=getattr(self.config, "logging_steps", 1),  # 기본값을 1로 변경 (매 step마다 로깅)
            logging_first_step=getattr(self.config, "logging_first_step", False),
            save_steps=self.config.save_steps,
            eval_steps=eval_steps,
            eval_strategy=eval_strategy,
            save_strategy="steps",
            load_best_model_at_end=load_best_model_at_end,
            metric_for_best_model=metric_for_best_model,
            greater_is_better=False,
            fp16=self.config.fp16 and not self.config.bf16,
            bf16=self.config.bf16,
            max_grad_norm=0.1,
            lr_scheduler_type="cosine",
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            report_to=[],  # TensorBoard 비활성화 (trainer_state.json으로 충분)
            # logging_dir=str(self.output_dir / "tensorboard_logs"),  # 불필요
        )
    
    def train(self):
        """모델 학습 실행"""
        start_time = time.time()
        
        # 모델과 데이터셋 로드
        self.load_model_and_tokenizer()
        self.load_dataset()
        
        # 학습 설정
        training_args = self.setup_training_args()
        
        # 데이터 콜레이터
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # gradient checkpointing
        if getattr(self.config, "gradient_checkpointing", False):
            try:
                self.model.gradient_checkpointing_enable()
            except Exception:
                pass

        callbacks = [ConsoleLoggingCallback()]
        objective = getattr(self.config, "objective", "causal_lm")
        if objective == "causal_lm" and self.eval_dataset is not None and len(self.eval_dataset) > 0:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=3,
                    early_stopping_threshold=0.001,
                )
            )

        # 트레이너 생성
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=data_collator,
            callbacks=callbacks,
        )
        
        # 학습 시작 로그
        config_dict = {
            "model_name": self.config.model_name,
            "model_id": self.config.model_id,
            "batch_size": self.config.batch_size,
            "learning_rate": self.config.learning_rate,
            "num_epochs": self.config.num_epochs,
            "use_lora": self.config.use_lora
        }
        self.logger.log_training_start(config_dict)
        
        console.print(f"[green]학습 시작: {self.config.model_name}[/green]")
        
        # 학습 실행
        trainer.train()
        
        # 모델 저장
        trainer.save_model()
        self.tokenizer.save_pretrained(str(self.output_dir))
        
        # 학습 완료 로그
        total_time = time.time() - start_time
        self.logger.log_training_complete(total_time)
        
        console.print(f"[green]학습 완료! 소요 시간: {format_time(total_time)}[/green]")
        console.print(f"[green]모델 저장 위치: {self.output_dir}[/green]")
        
        return trainer
    
    def evaluate_model(self, test_data_path: Optional[str] = None):
        """모델 평가"""
        if test_data_path:
            # 테스트 데이터로 평가
            with open(test_data_path, 'r', encoding='utf-8') as f:
                test_data = [json.loads(line) for line in f]
            
            test_dataset = UnsupervisedDataset(
                test_data, self.tokenizer, self.config.max_length
            )
            
            # 평가 실행
            trainer = Trainer(
                model=self.model,
                eval_dataset=test_dataset,
                data_collator=DataCollatorForLanguageModeling(
                    tokenizer=self.tokenizer, mlm=False
                )
            )
            
            eval_results = trainer.evaluate()
            self.logger.log_evaluation(eval_results)
            
            return eval_results
        
    def generate_text(self, prompt: str, max_length: int = 512):
        """텍스트 생성"""
        if self.model is None or self.tokenizer is None:
            raise ValueError("모델이 로드되지 않았습니다.")
            
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(
            outputs[0], skip_special_tokens=True
        )
        
        # 입력 프롬프트 제거
        generated_text = generated_text[len(prompt):].strip()
        
        return generated_text 