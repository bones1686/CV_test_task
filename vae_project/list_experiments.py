"""
Скрипт для просмотра списка сохранённых экспериментов.

Использование:
    python list_experiments.py           # Показать все эксперименты
    python list_experiments.py --detailed # Подробный вывод
"""

import argparse
import json
from pathlib import Path


def list_experiments(detailed: bool = False) -> None:
    """
    Выводит список всех сохранённых экспериментов.
    
    Args:
        detailed: Показывать подробную информацию
    """
    project_root = Path(__file__).parent
    experiments_dir = project_root / "experiments"
    experiments_index = experiments_dir / "experiments.json"
    
    if not experiments_index.exists():
        print("[i] Нет сохранённых экспериментов.")
        print("\nСохраните эксперимент командой:")
        print('  python save_experiment.py "название" --description "описание"')
        return
    
    with open(experiments_index, "r", encoding="utf-8") as f:
        experiments = json.load(f)
    
    if not experiments:
        print("[i] Нет сохранённых экспериментов.")
        return
    
    print(f"\n=== Сохранённые эксперименты ({len(experiments)}) ===\n")
    print("=" * 80)
    
    for exp in experiments:
        exp_id = exp.get("id", "?")
        name = exp.get("name", "Без названия")
        folder = exp.get("folder", "")
        timestamp = exp.get("datetime", "")[:16].replace("T", " ")
        description = exp.get("description", "")
        metrics = exp.get("metrics", {})
        
        if detailed:
            print(f"+-- #{exp_id}: {name}")
            print(f"|   Папка: experiments/{folder}")
            print(f"|   Дата: {timestamp}")
            if description:
                print(f"|   Описание: {description}")
            if metrics:
                epochs = metrics.get("epochs", "N/A")
                train_loss = metrics.get("final_train_loss")
                val_loss = metrics.get("final_val_loss")
                train_str = f"{train_loss:.2f}" if isinstance(train_loss, (int, float)) else "N/A"
                val_str = f"{val_loss:.2f}" if isinstance(val_loss, (int, float)) else "N/A"
                print(f"|   Метрики: {epochs} эпох, Train Loss: {train_str}, Val Loss: {val_str}")
            print("+" + "-" * 79)
        else:
            # Компактный вывод
            metrics_str = ""
            if metrics:
                val_loss = metrics.get("final_val_loss")
                if isinstance(val_loss, (int, float)):
                    metrics_str = f" | Val Loss: {val_loss:.2f}"
            
            desc_short = description[:40] + "..." if len(description) > 40 else description
            print(f"  #{exp_id:2d} | {timestamp} | {name:25s}{metrics_str}")
            if desc_short:
                print(f"       -> {desc_short}")
    
    print("=" * 80)
    print(f"\n[?] Подробнее: python list_experiments.py --detailed")
    print(f"[i] Папка экспериментов: {experiments_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Просмотр списка сохранённых экспериментов VAE"
    )
    parser.add_argument(
        "-d", "--detailed",
        action="store_true",
        help="Показать подробную информацию о каждом эксперименте"
    )
    
    args = parser.parse_args()
    list_experiments(detailed=args.detailed)


if __name__ == "__main__":
    main()
