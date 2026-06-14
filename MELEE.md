# Обучение ближника

Новая версия ближника использует профиль `melee`, RTX/CUDA, macro-действия и маленькую GRU-память на последние 8 состояний.

Старые модели не затираются:

- старая GPU: `tabs_melee_gpu.pt`
- новая skill-модель: `tabs_melee_skill_gpu.pt`
- новая лучшая skill-модель: `tabs_melee_skill_gpu_best.pt`
- модель после обучения на твоих боях: `tabs_melee_skill_demo_gpu.pt`

## Что улучшено

- Macro actions: `approach`, `strafe_left`, `strafe_right`, `attack`, `approach_attack`, `left_attack`, `right_attack`, `retreat_attack`, `hold_range`, `circle_left`, `circle_right`.
- GRU-память: модель видит не один кадр, а короткую историю.
- Больше телеметрии: 3 ближайших врага, угол до цели, сторона, скорость, готовность атаки, возраст последней атаки.
- Награды агрессивнее: штраф за время, отход без причины, удар далеко/не лицом; плюс за сближение, поворот к цели, урон, убийство.
- Demo recording: можно записать твои бои и перед обучением заставить модель копировать тебя.

## Запуск чистого обучения

```powershell
.\start-melee-gpu-training.ps1
```

Потом в TABS:

1. Запусти бой.
2. Вселись в своего юнита.
3. После первого боя перезапуск дальше автоматический.

Статистика:

```powershell
.\show-training-stats.ps1
```

Остановка:

```powershell
.\stop-training.ps1
```

## Запись твоих боёв

```powershell
.\start-demo-recording.ps1
```

В TABS:

1. Запусти бой.
2. Вселись в юнита.
3. Нажми `R`, чтобы включить запись.
4. Играй сам.
5. Нажми `R`, чтобы выключить запись, или просто останови recorder.

Файл демо:

```text
human_melee_demo.jsonl
```

Остановка recorder:

```powershell
.\stop-training.ps1
```

## Обучение после твоих боёв

Когда `human_melee_demo.jsonl` уже есть:

```powershell
.\start-melee-gpu-training-with-demo.ps1
```

Сначала модель копирует твои действия, потом продолжает RL-обучение сама.

## Проверка лучшей новой модели

```powershell
.\start-melee-gpu-eval.ps1
```

Скрипт берёт `tabs_melee_skill_gpu_best.pt`, если он есть. Иначе берёт последнюю `tabs_melee_skill_gpu.pt`.
