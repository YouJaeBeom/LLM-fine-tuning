#!/usr/bin/env python3
"""
시나리오별 모델 QLoRA 파인튜닝 스크립트

각 시나리오(balanced, left_heavy, right_heavy, neutral_heavy)에 대해
모든 모델을 QLoRA 파인튜닝합니다.
"""

import os
import sys
import subprocess
import time
import threading
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, BarColumn
from rich.live import Live
from rich.panel import Panel
from rich.layout import Layout

console = Console()

# 모델 정의
MODELS = {
    # "phi4-mini": {
    #     "script_path": "models/phi4-mini/train_phi.py", 
    #     "checkpoint_dir": "checkpoints/phi4-mini",
    #     "description": "Phi-4-mini-instruct"
    # },
    "llama3.2-3b": {
        "script_path": "models/llama3.2-3b/train_llama.py",
        "checkpoint_dir": "checkpoints/llama3.2-3b",
        "description": "Llama-3.2-3B-Instruct"
    },
    # "qwen3-4b": {
    #     "script_path": "models/qwen3-4b/train_qwen.py",
    #     "checkpoint_dir": "checkpoints/qwen3-4b",
    #     "description": "Qwen3-4B"
    # },
    "gemma3-4b": {
        "script_path": "models/gemma3-4b/train_gemma.py",
        "checkpoint_dir": "checkpoints/gemma3-4b", 
        "description": "Gemma-3-4B-IT"
    },
}

# 시나리오 정의
SCENARIOS = ["balanced_50_50"]

SCENARIOS_DIR = "data/balanced_datasets"
# 반복 학습 횟수
REPEAT_COUNT = 3

def check_data_files():
    """시나리오 데이터 파일 존재 확인"""
    console.print("[yellow]시나리오 데이터 파일 확인 중...[/yellow]")
    
    missing_files = []
    for scenario in SCENARIOS:
        data_file = f"{SCENARIOS_DIR}/{scenario}_finetune.jsonl"
        if not os.path.exists(data_file):
            missing_files.append(data_file)
    
    if missing_files:
        console.print("[red]다음 데이터 파일들이 없습니다:[/red]")
        for file in missing_files:
            console.print(f"  - {file}")
        console.print("[yellow]1_extreme_prepare_scenario_datasets.py를 먼저 실행하세요.[/yellow]")
        return False
    
    console.print("[green]모든 시나리오 데이터 파일이 존재합니다.[/green]")
    return True

def tail_log_file(log_file: Path, stop_event: threading.Event):
    """로그 파일을 실시간으로 tail하는 함수"""
    if not log_file.exists():
        return
    
    with open(log_file, 'r') as f:
        # 파일 끝으로 이동
        f.seek(0, 2)
        
        while not stop_event.is_set():
            line = f.readline()
            if line:
                # 학습 진행률이나 중요한 정보만 출력
                if any(keyword in line.lower() for keyword in ['epoch', 'loss', 'learning_rate', 'step', 'training', 'error', 'completed']):
                    console.print(f"[dim]  → {line.strip()}[/dim]")
            else:
                time.sleep(0.5)

def run_training(model_name: str, model_config: dict, scenario: str, repeat_num: int):
    """개별 모델 학습 실행"""
    data_path = f"{SCENARIOS_DIR}/{scenario}_finetune.jsonl"
    output_dir = f"{model_config['checkpoint_dir']}_{scenario}_run{repeat_num}"
    
    # 가상환경 활성화 및 학습 실행
    cmd = [
        "bash", "-c",
        # f"source /home/jbyou/2025WSDM/wsdm/bin/activate && "
        f"python {model_config['script_path']} "
        f"--data_path {data_path} "
        f"--output_dir {output_dir}"
    ]
    
    console.print(f"\n[bold blue]🚀 시작: {model_config['description']} - {scenario} 시나리오 (Run {repeat_num})[/bold blue]")
    console.print(f"[dim]📁 출력 디렉토리: {output_dir}[/dim]")
    console.print(f"[dim]📄 데이터 파일: {data_path}[/dim]")
    
    start_time = time.time()
    
    try:
        # 로그 파일 설정
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        log_file = log_dir / f"{model_name}_{scenario}_run{repeat_num}.log"
        
        console.print(f"[dim]📝 로그 파일: {log_file}[/dim]")
        console.print("[yellow]학습 시작... (실시간 로그 출력)[/yellow]")
        
        # 로그 tail을 위한 스레드 설정
        stop_event = threading.Event()
        log_thread = threading.Thread(target=tail_log_file, args=(log_file, stop_event))
        
        # 프로세스 실행
        with open(log_file, 'w') as f:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=os.getcwd(),
                bufsize=1,
                universal_newlines=True
            )
            
            # 실시간 출력
            for line in iter(process.stdout.readline, ''):
                f.write(line)
                f.flush()
                
                # 중요한 로그만 실시간 출력
                if any(keyword in line.lower() for keyword in ['epoch', 'loss', 'learning_rate', 'step', 'training', 'error', 'completed', 'saving']):
                    console.print(f"[dim]  → {line.strip()}[/dim]")
            
            process.wait()
        
        stop_event.set()
        
        end_time = time.time()
        duration = end_time - start_time
        hours = int(duration // 3600)
        minutes = int((duration % 3600) // 60)
        seconds = int(duration % 60)
        
        if process.returncode == 0:
            console.print(f"[bold green]✅ 완료: {model_config['description']} - {scenario} Run {repeat_num}[/bold green]")
            console.print(f"[green]⏱️  소요시간: {hours:02d}:{minutes:02d}:{seconds:02d}[/green]")
            console.print(f"[green]📁 체크포인트: {output_dir}[/green]")
            return True
        else:
            console.print(f"[bold red]❌ 실패: {model_config['description']} - {scenario} Run {repeat_num}[/bold red]")
            console.print(f"[red]🚨 종료 코드: {process.returncode}[/red]")
            console.print(f"[red]📝 로그 파일: {log_file}[/red]")
            
            # 마지막 몇 줄의 로그 출력
            if log_file.exists():
                console.print("[red]마지막 로그 내용:[/red]")
                with open(log_file, 'r') as f:
                    lines = f.readlines()
                    for line in lines[-10:]:  # 마지막 10줄
                        console.print(f"[red]  {line.strip()}[/red]")
            return False
            
    except Exception as e:
        console.print(f"[bold red]💥 오류: {model_config['description']} - {scenario} Run {repeat_num}[/bold red]")
        console.print(f"[red]🔍 오류 내용: {str(e)}[/red]")
        return False

def main():
    """메인 함수"""
    console.print("[bold blue]🎯 시나리오별 모델 QLoRA 반복 파인튜닝 시작[/bold blue]")
    console.print(f"[cyan]📊 실행 계획: {len(MODELS)}개 모델 × {len(SCENARIOS)}개 시나리오 × {REPEAT_COUNT}회 반복 = {len(MODELS) * len(SCENARIOS) * REPEAT_COUNT}개 작업[/cyan]")
    
    # 데이터 파일 확인
    if not check_data_files():
        return
    
    # 결과 추적
    results = {}
    total_tasks = len(MODELS) * len(SCENARIOS) * REPEAT_COUNT
    completed_tasks = 0
    
    # 진행 상황 테이블
    table = Table(title="QLoRA 반복 파인튜닝 진행 상황")
    table.add_column("모델", style="cyan")
    table.add_column("시나리오", style="magenta")
    table.add_column("Run", style="yellow")
    table.add_column("상태", style="green")
    table.add_column("출력 디렉토리", style="blue")
    
    console.print(f"[yellow]총 {total_tasks}개의 학습 작업을 실행합니다. (모델: {len(MODELS)}, 시나리오: {len(SCENARIOS)}, 반복: {REPEAT_COUNT}회)[/yellow]")
    
    # 결과 딕셔너리 초기화
    for model_name in MODELS.keys():
        results[model_name] = {}
        for scenario in SCENARIOS:
            results[model_name][scenario] = {}
    
    # 라운드별로 모든 모델/시나리오 조합을 실행
    for repeat_num in range(1, REPEAT_COUNT + 1):
        console.print(f"\n[bold magenta]🎯 ========== Round {repeat_num}/{REPEAT_COUNT} 시작 ===========[/bold magenta]")
        console.print(f"[yellow]이번 라운드 작업: {len(MODELS) * len(SCENARIOS)}개[/yellow]")
        
        round_start_time = time.time()
        
        for model_idx, (model_name, model_config) in enumerate(MODELS.items(), 1):
            console.print(f"\n[bold cyan]📱 모델 {model_idx}/{len(MODELS)}: {model_config['description']}[/bold cyan]")
            
            for scenario_idx, scenario in enumerate(SCENARIOS, 1):
                console.print(f"[cyan]  📋 시나리오 {scenario_idx}/{len(SCENARIOS)}: {scenario}[/cyan]")
                
                success = run_training(model_name, model_config, scenario, repeat_num)
                results[model_name][scenario][repeat_num] = success
                completed_tasks += 1
                
                # 테이블 업데이트
                status = "✅ 성공" if success else "❌ 실패"
                output_dir = f"{model_config['checkpoint_dir']}_{scenario}_run{repeat_num}"
                table.add_row(
                    model_config['description'],
                    scenario,
                    f"Run {repeat_num}",
                    status,
                    output_dir
                )
                
                # 전체 진행률 계산
                progress_percent = (completed_tasks / total_tasks) * 100
                console.print(f"[bold blue]📊 전체 진행률: {completed_tasks}/{total_tasks} ({progress_percent:.1f}%)[/bold blue]")
                
                # GPU 메모리 정리를 위한 짧은 대기
                if success:
                    console.print("[dim]GPU 메모리 정리 중... (3초 대기)[/dim]")
                    time.sleep(3)
        
        # 각 라운드 완료 후 중간 결과 출력
        round_end_time = time.time()
        round_duration = round_end_time - round_start_time
        round_hours = int(round_duration // 3600)
        round_minutes = int((round_duration % 3600) // 60)
        round_seconds = int(round_duration % 60)
        
        console.print(f"\n[bold green]🎉 ========== Round {repeat_num} 완료! ===========[/bold green]")
        console.print(f"[green]⏱️  라운드 소요시간: {round_hours:02d}:{round_minutes:02d}:{round_seconds:02d}[/green]")
        
        round_success = sum(sum(1 for run_num, success in runs.items() if run_num == repeat_num and success) for scenarios in results.values() for runs in scenarios.values())
        round_total = len(MODELS) * len(SCENARIOS)
        console.print(f"[cyan]📈 Round {repeat_num} 성공률: {round_success}/{round_total} ({(round_success/round_total)*100:.1f}%)[/cyan]")
        
        # 지금까지의 누적 성공률
        total_completed_so_far = completed_tasks
        total_success_so_far = sum(sum(sum(runs.values()) for runs in scenarios.values()) for scenarios in results.values())
        console.print(f"[blue]📊 누적 성공률: {total_success_so_far}/{total_completed_so_far} ({(total_success_so_far/total_completed_so_far)*100:.1f}%)[/blue]")
        
        if repeat_num < REPEAT_COUNT:
            console.print(f"[yellow]⏸️  다음 라운드까지 10초 대기... (GPU 메모리 정리)[/yellow]")
            for i in range(10, 0, -1):
                console.print(f"[dim]  {i}초 남음...[/dim]")
                time.sleep(1)
    
    # 최종 결과 출력
    console.print(table)
    
    # 요약 통계
    total_success = sum(sum(sum(runs.values()) for runs in scenarios.values()) for scenarios in results.values())
    total_failure = total_tasks - total_success
    
    console.print(f"\n[bold]최종 결과:[/bold]")
    console.print(f"[green]성공: {total_success}개[/green]")
    console.print(f"[red]실패: {total_failure}개[/red]")
    
    if total_failure > 0:
        console.print(f"\n[yellow]실패한 작업들:[/yellow]")
        for model_name, scenarios in results.items():
            for scenario, runs in scenarios.items():
                for run_num, success in runs.items():
                    if not success:
                        console.print(f"  - {MODELS[model_name]['description']} - {scenario} - Run {run_num}")
    
    # 모델별 시나리오별 성공률 요약
    console.print(f"\n[bold cyan]모델별 성공률 요약:[/bold cyan]")
    for model_name, scenarios in results.items():
        model_success = sum(sum(runs.values()) for runs in scenarios.values())
        model_total = len(scenarios) * REPEAT_COUNT
        success_rate = (model_success / model_total) * 100 if model_total > 0 else 0
        console.print(f"  {MODELS[model_name]['description']}: {model_success}/{model_total} ({success_rate:.1f}%)")
    
    console.print(f"\n[bold green]시나리오별 QLoRA 반복 파인튜닝 완료![/bold green]")
    console.print(f"[blue]생성된 모델 수: 각 모델별로 {len(SCENARIOS)}개 시나리오 × {REPEAT_COUNT}회 반복 = {len(SCENARIOS) * REPEAT_COUNT}개씩[/blue]")

if __name__ == "__main__":
    main() 