# TABS RL Bridge

Прототип моста между TABS и локальным Python-контроллером:

- BepInEx-плагин на C# ищет юнита под управлением игрока через механику
  Possession.
- Каждый `FixedUpdate` плагин ищет ближайшего живого врага и отправляет
  координаты по UDP на `127.0.0.1:5000`.
- `main.py` принимает JSON, печатает расстояние и выполняет простую
  политику-заглушку: зажимает `W` вдали от врага, кликает левой кнопкой мыши
  вблизи.
- `train_cpu.py` обучает CPU-дружественную Rainbow-lite DQN-модель и сохраняет
  веса в `tabs_rainbow_cpu.pt`.
- Python отправляет действия по UDP на `127.0.0.1:5001`. Плагин применяет
  движение и атаки напрямую внутри Unity: активное окно игры больше не нужно.
- После первого вручную запущенного боя плагин сам перезапускает раунды,
  заново вселяется в выбранного юнита и применяет curriculum.
- Клавиша `T` переключает обычное время и ускорение `x2`.

## Структура

```text
TabsRlBridge/
  Plugin.cs
  TabsRlBridge.csproj
main.py
train_cpu.py
requirements.txt
start-training.ps1
stop-training.ps1
show-training-stats.ps1
```

## Подключенные DLL

Проект уже ссылается на нужные библиотеки из установленной игры:

```text
C:\Program Files (x86)\Totally Accurate Battle Simulator\BepInEx\core\BepInEx.dll
C:\Program Files (x86)\Totally Accurate Battle Simulator\TotallyAccurateBattleSimulator_Data\Managed\Assembly-CSharp.dll
C:\Program Files (x86)\Totally Accurate Battle Simulator\TotallyAccurateBattleSimulator_Data\Managed\Sirenix.Serialization.dll
C:\Program Files (x86)\Totally Accurate Battle Simulator\TotallyAccurateBattleSimulator_Data\Managed\UnityEngine.dll
C:\Program Files (x86)\Totally Accurate Battle Simulator\TotallyAccurateBattleSimulator_Data\Managed\UnityEngine.CoreModule.dll
C:\Program Files (x86)\Totally Accurate Battle Simulator\TotallyAccurateBattleSimulator_Data\Managed\UnityEngine.InputLegacyModule.dll
C:\Program Files (x86)\Totally Accurate Battle Simulator\TotallyAccurateBattleSimulator_Data\Managed\UnityEngine.JSONSerializeModule.dll
C:\Program Files (x86)\Totally Accurate Battle Simulator\TotallyAccurateBattleSimulator_Data\Managed\UnityEngine.PhysicsModule.dll
```

В Rider или Visual Studio откройте `TabsRlBridge/TabsRlBridge.csproj`.

## Сборка и установка плагина

Из корня проекта соберите DLL:

```powershell
dotnet build .\TabsRlBridge\TabsRlBridge.csproj -c Release
```

Каталог игры находится в `Program Files (x86)`, поэтому для установки откройте
PowerShell от имени администратора и выполните:

```powershell
.\install-plugin.ps1
```

Скрипт повторно соберет DLL и скопирует ее в `BepInEx\plugins`.

После запуска игры строка `TABS RL Bridge 1.0.1` должна появиться в:

```text
C:\Program Files (x86)\Totally Accurate Battle Simulator\BepInEx\LogOutput.log
```

## Запуск Python-контроллера

Рекомендуемый первый запуск без управления:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r .\requirements.txt
python .\main.py --no-input
```

Затем:

1. Запустите TABS.
2. Начните бой.
3. Вселитесь в юнита через Possession.
4. Проверьте поток расстояний в консоли Python.
5. Нажмите `T`, чтобы включить или выключить ускорение `x2`.
6. Остановите сервер и запустите управление:

```powershell
python .\main.py
```

Окно TABS должно быть активным: `PyDirectInput` отправляет ввод текущему окну.

## Формат UDP-пакета

```json
{
  "sequence": 42,
  "time_scale": 2.0,
  "has_enemy": true,
  "enemy_count": 1,
  "player_runtime_index": 7,
  "enemy_runtime_index": 12,
  "player_dead": false,
  "player_health": 100.0,
  "player_max_health": 100.0,
  "player_grounded": true,
  "player_x": 1.0,
  "player_y": 2.0,
  "player_z": 3.0,
  "player_velocity_x": 0.0,
  "player_velocity_y": 0.0,
  "player_velocity_z": 1.0,
  "player_forward_x": 0.0,
  "player_forward_y": 0.0,
  "player_forward_z": 1.0,
  "enemy_x": 5.0,
  "enemy_y": 2.0,
  "enemy_z": 3.0,
  "enemy_health": 80.0,
  "enemy_max_health": 100.0,
  "enemy_velocity_x": 0.0,
  "enemy_velocity_y": 0.0,
  "enemy_velocity_z": 0.0
}
```

Если живого врага нет, `has_enemy` равен `false`.

## Почему fixedDeltaTime не умножается

Для стабильности рэгдоллов плагин сохраняет исходный
`Time.fixedDeltaTime`, обычно `0.02`. При ускорении `x2` Unity выполняет больше
физических шагов за реальную секунду, но размер шага симуляции не растет.

Формула `Time.fixedDeltaTime = 0.02f * Time.timeScale` уменьшила бы нагрузку,
но укрупнила бы шаг симуляции. Для TABS это повышает риск нестабильной физики.

## Следующий этап RL

Для первого CPU-обучения остановите диагностический `main.py`, затем установите
CPU-сборку PyTorch:

```powershell
.\.venv\Scripts\python.exe -m pip install torch `
  --index-url https://download.pytorch.org/whl/cpu
```

Запустите обучение:

```powershell
.\start-training.ps1
```

Модель выбирает движение, ожидание и атаку. Плагин применяет команды напрямую
в Unity. Награда учитывает сближение, нанесенный и полученный урон, убийство
врага, победу и смерть. Урон привязан к `enemy_runtime_index`, поэтому смена
ближайшего врага не создает ложную награду. Веса сохраняются в
`tabs_rainbow_cpu.pt`.

Живая статистика:

```powershell
.\show-training-stats.ps1
```

Тренер печатает скорость обучения `SPS`, `epsilon`, параметры prioritized
replay, loss, дистанцию, здоровье, награду эпизода, среднюю награду последних
20 эпизодов, победы/смерти и распределение действий. История сохраняется в
`training_metrics_v2.csv`.

Остановка:

```powershell
.\stop-training.ps1
```

Алгоритм использует Double DQN, Dueling network, prioritized replay и
трехшаговые returns. Эти приемы улучшают эффективность данных без тяжелой
модели и подходят для CPU.

Первый бой настройте и запустите вручную. Выберите своего юнита через
Possession. На стороне врага заранее поставьте пул противников: например,
дубиносцев и копейщиков. После завершения первого боя тренер работает сам:

- перезапускает раунд;
- снова вселяется в выбранную команду;
- обучается на `x3`;
- каждые 10 обучающих боев проводит 3 eval-боя на `x1`;
- постепенно повышает здоровье противников;
- использует расставленный вручную состав противников без замены юнитов.

Последние веса сохраняются в `tabs_rainbow_cpu.pt`. Лучшая модель по eval win
rate сохраняется отдельно:

```text
tabs_rainbow_cpu_best.pt
```

Запуск готовой лучшей модели без обучения и exploration:

```powershell
.\.venv\Scripts\python.exe .\train_cpu.py --eval `
  --model .\tabs_rainbow_cpu_best.pt
```

В режиме `--eval` скорость по умолчанию равна `x1`. Следующий большой прирост
скорости: несколько параллельных экземпляров игры для сбора опыта.
