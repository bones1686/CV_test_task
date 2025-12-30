"""
Скрипт для сохранения текущего эксперимента.

Использование:
    python save_experiment.py "название_эксперимента" --description "описание"
    
Пример:
    python save_experiment.py "baseline_latent64" --description "Базовый VAE, latent_dim=64, 50 эпох"
"""

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path


def save_experiment(name: str, description: str = "") -> str:
    """
    Сохраняет текущий эксперимент в папку experiments/.
    
    Args:
        name: Название эксперимента (будет использовано как имя папки)
        description: Описание эксперимента
        
    Returns:
        Путь к сохранённому эксперименту
    """
    # Пути
    project_root = Path(__file__).parent
    outputs_dir = project_root / "outputs"
    config_file = project_root / "configs" / "config.yaml"
    experiments_dir = project_root / "experiments"
    experiments_index = experiments_dir / "experiments.json"
    
    # Создаём папку experiments если не существует
    experiments_dir.mkdir(exist_ok=True)
    
    # Генерируем уникальное имя с временной меткой
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{timestamp}_{name}"
    experiment_path = experiments_dir / experiment_name
    
    # Проверяем, существует ли outputs
    if not outputs_dir.exists():
        raise FileNotFoundError(f"Папка outputs не найдена: {outputs_dir}")
    
    # Копируем outputs
    print(f"[*] Сохранение эксперимента: {experiment_name}")
    shutil.copytree(outputs_dir, experiment_path / "outputs")
    print(f"    [+] Скопированы outputs (чекпоинты, изображения, логи)")
    
    # Копируем конфиг
    if config_file.exists():
        shutil.copy(config_file, experiment_path / "config.yaml")
        print(f"    [+] Скопирован config.yaml")
    
    # Читаем метрики из последнего чекпоинта
    final_checkpoint = experiment_path / "outputs" / "checkpoints" / "checkpoint_final.pt"
    metrics = {}
    if final_checkpoint.exists():
        try:
            import torch
            checkpoint = torch.load(final_checkpoint, map_location="cpu", weights_only=False)
            history = checkpoint.get("history", {})
            if history:
                metrics = {
                    "final_train_loss": history.get("train_loss", [None])[-1],
                    "final_val_loss": history.get("val_loss", [None])[-1],
                    "epochs": checkpoint.get("epoch", None),
                }
                print(f"    [+] Извлечены метрики из чекпоинта")
        except Exception as e:
            print(f"    [!] Не удалось прочитать метрики: {e}")
    
    # Создаём/обновляем индекс экспериментов
    experiments = []
    if experiments_index.exists():
        with open(experiments_index, "r", encoding="utf-8") as f:
            experiments = json.load(f)
    
    # Добавляем новый эксперимент
    experiment_info = {
        "id": len(experiments) + 1,
        "name": name,
        "folder": experiment_name,
        "timestamp": timestamp,
        "datetime": datetime.now().isoformat(),
        "description": description,
        "metrics": metrics,
    }
    experiments.append(experiment_info)
    
    # Сохраняем индекс
    with open(experiments_index, "w", encoding="utf-8") as f:
        json.dump(experiments, f, indent=2, ensure_ascii=False)
    print(f"    [+] Обновлён индекс экспериментов")
    
    # Сохраняем README в папку эксперимента
    train_loss_str = f"{metrics.get('final_train_loss'):.4f}" if isinstance(metrics.get('final_train_loss'), (int, float)) else "N/A"
    val_loss_str = f"{metrics.get('final_val_loss'):.4f}" if isinstance(metrics.get('final_val_loss'), (int, float)) else "N/A"
    
    readme_content = f"""# Эксперимент: {name}

**Дата:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Описание
{description or "Нет описания"}

## Метрики
- Эпох: {metrics.get('epochs', 'N/A')}
- Train Loss: {train_loss_str}
- Val Loss: {val_loss_str}

## Структура
```
{experiment_name}/
├── config.yaml          # Конфигурация эксперимента
├── README.md            # Этот файл
└── outputs/
    ├── checkpoints/     # Сохранённые модели
    ├── images/          # Сгенерированные изображения
    └── logs/            # Графики обучения
```
"""
    with open(experiment_path / "README.md", "w", encoding="utf-8") as f:
        f.write(readme_content)
    
    print(f"\n[OK] Эксперимент сохранён: {experiment_path}")
    return str(experiment_path)


def main():
    parser = argparse.ArgumentParser(
        description="Сохранение текущего эксперимента VAE",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python save_experiment.py baseline
  python save_experiment.py "latent128_lr0005" -d "Увеличенное латентное пространство"
  python save_experiment.py exp_v2 --description "Тест с batch_size=256"
        """
    )
    parser.add_argument(
        "name",
        type=str,
        help="Название эксперимента (используется как имя папки)"
    )
    parser.add_argument(
        "-d", "--description",
        type=str,
        default="",
        help="Описание эксперимента"
    )
    
    args = parser.parse_args()
    
    try:
        save_experiment(args.name, args.description)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        exit(1)


if __name__ == "__main__":
    main()
