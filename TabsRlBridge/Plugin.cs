using System;
using System.Collections;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using BepInEx;
using Landfall.TABS;
using Landfall.TABS.GameMode;
using UnityEngine;

namespace TabsRlBridge
{
    [BepInPlugin(PluginGuid, PluginName, PluginVersion)]
    public sealed class Plugin : BaseUnityPlugin
    {
        public const string PluginGuid = "local.tabs.rlbridge";
        public const string PluginName = "TABS RL Bridge";
        public const string PluginVersion = "1.1.0";

        private const string Host = "127.0.0.1";
        private const int TelemetryPort = 5000;
        private const int CommandPort = 5001;
        private const float AcceleratedTimeScale = 10.0f;
        private const float MaxTrainingTimeScale = 10.0f;
        private const float ControllerLookupInterval = 1.0f;
        private const float UnitCacheInterval = 0.25f;
        private const float CommandTimeout = 0.75f;
        private const float RestartDelay = 0.75f;
        private const float RestartTimeout = 10.0f;
        private const int EnemyTelemetrySlots = 3;

        private readonly IPEndPoint _telemetryEndpoint =
            new IPEndPoint(IPAddress.Parse(Host), TelemetryPort);
        private static readonly MethodInfo RestartMatchMethod =
            typeof(BaseGameMode).GetMethod(
                "RestartMatch",
                BindingFlags.Instance | BindingFlags.NonPublic);
        private static readonly MethodInfo CanStartGameMethod =
            typeof(BaseGameMode).GetMethod(
                "CanStartGame",
                BindingFlags.Instance | BindingFlags.NonPublic);

        private UdpClient _udpClient;
        private UdpClient _commandReceiver;
        private CameraAbilityPossess _possessController;
        private Unit[] _cachedUnits = new Unit[0];
        private Unit _nearestEnemy;
        private Unit _lastPossessedUnit;
        private Team _lastPlayerTeam;
        private Vector3 _lastPlayerPosition;
        private TelemetryPacket _lastTelemetryPacket;
        private GeneralInput _controlledInput;
        private ActionCommand _latestCommand;
        private float _nextControllerLookupTime;
        private float _nextUnitCacheTime;
        private float _lastCommandTime = float.NegativeInfinity;
        private float _normalTimeScale;
        private float _normalFixedDeltaTime;
        private float _requestedTimeScale = 1.0f;
        private bool _isAccelerated;
        private int _sequence;
        private int _lastAttackCommandSequence = -1;
        private float _lastAttackTime = float.NegativeInfinity;
        private bool _terminalPacketSent;
        private bool _restartInProgress;
        private bool _demoRecording;

        private void Awake()
        {
            _normalTimeScale = Time.timeScale;
            _normalFixedDeltaTime = Time.fixedDeltaTime;
            _udpClient = new UdpClient();
            _commandReceiver = new UdpClient(new IPEndPoint(IPAddress.Loopback, CommandPort));
            _commandReceiver.Client.Blocking = false;
            Logger.LogInfo(
                $"Ready. Telemetry UDP: {Host}:{TelemetryPort}; commands: {Host}:{CommandPort}. " +
                $"T: time x{AcceleratedTimeScale:0.#}; R: human demo recording.");

            Logger.LogInfo(
                $"Готово. Телеметрия UDP: {Host}:{TelemetryPort}; команды: {Host}:{CommandPort}. " +
                $"Клавиша T: ускорение x{AcceleratedTimeScale:0.#}.");
        }

        private void Update()
        {
            PollCommands();
            if (Time.unscaledTime - _lastCommandTime > CommandTimeout)
            {
                _requestedTimeScale = _normalTimeScale;
            }

            if (Input.GetKeyDown(KeyCode.T))
            {
                ToggleTimeScale();
            }

            if (Input.GetKeyDown(KeyCode.R))
            {
                _demoRecording = !_demoRecording;
                Logger.LogInfo($"Human demo recording: {(_demoRecording ? "ON" : "OFF")}.");
            }

            if (_isAccelerated || !Mathf.Approximately(_requestedTimeScale, _normalTimeScale))
            {
                // TABS меняет timeScale для встроенного slow-motion. В режиме обучения
                // удерживаем выбранную скорость и стабильный физический шаг.
                Time.timeScale = _isAccelerated
                    ? AcceleratedTimeScale
                    : Mathf.Clamp(_requestedTimeScale, 0.25f, MaxTrainingTimeScale);
                Time.fixedDeltaTime = _normalFixedDeltaTime;
            }
        }

        private void FixedUpdate()
        {
            Unit playerUnit;
            if (!TryGetPossessedUnit(out playerUnit))
            {
                SendTerminalPacketOnPossessionLost();
                return;
            }

            Vector3 playerPosition = GetUnitPosition(playerUnit);
            if (_lastPossessedUnit != playerUnit)
            {
                _terminalPacketSent = false;
            }
            _lastPossessedUnit = playerUnit;
            _lastPlayerTeam = playerUnit.Team;
            _lastPlayerPosition = playerPosition;
            int enemyCount;
            Unit enemyUnit = FindNearestEnemy(playerUnit, playerPosition, out enemyCount);
            _nearestEnemy = enemyUnit;
            SendTelemetry(playerUnit, playerPosition, enemyUnit, enemyCount);
        }

        private void LateUpdate()
        {
            ApplyLatestCommand();
        }

        private bool TryGetPossessedUnit(out Unit unit)
        {
            unit = null;

            if (_possessController == null && Time.unscaledTime >= _nextControllerLookupTime)
            {
                _nextControllerLookupTime = Time.unscaledTime + ControllerLookupInterval;
                CameraAbilityPossess[] controllers =
                    UnityEngine.Object.FindObjectsOfType<CameraAbilityPossess>();

                foreach (CameraAbilityPossess controller in controllers)
                {
                    if (controller != null && controller.IsPossessing)
                    {
                        _possessController = controller;
                        break;
                    }
                }
            }

            if (_possessController == null ||
                !_possessController.IsPossessing ||
                _possessController.currentUnit == null)
            {
                return false;
            }

            unit = _possessController.currentUnit;
            return true;
        }

        private Unit FindNearestEnemy(
            Unit playerUnit,
            Vector3 playerPosition,
            out int enemyCount)
        {
            return FindNearestEnemy(
                playerUnit.Team,
                playerUnit,
                playerPosition,
                out enemyCount);
        }

        private Unit FindNearestEnemy(
            Team playerTeam,
            Unit playerUnit,
            Vector3 playerPosition,
            out int enemyCount,
            bool forceCacheRefresh = false)
        {
            Unit nearestEnemy = null;
            float nearestSqrDistance = float.PositiveInfinity;
            enemyCount = 0;

            if (forceCacheRefresh || Time.unscaledTime >= _nextUnitCacheTime)
            {
                _nextUnitCacheTime = Time.unscaledTime + UnitCacheInterval;
                _cachedUnits = UnityEngine.Object.FindObjectsOfType<Unit>();
            }

            foreach (Unit candidate in _cachedUnits)
            {
                if (candidate == null ||
                    candidate == playerUnit ||
                    IsDead(candidate) ||
                    candidate.Team == playerTeam)
                {
                    continue;
                }

                enemyCount++;
                Vector3 candidatePosition = GetUnitPosition(candidate);
                float sqrDistance = (candidatePosition - playerPosition).sqrMagnitude;
                if (sqrDistance < nearestSqrDistance)
                {
                    nearestEnemy = candidate;
                    nearestSqrDistance = sqrDistance;
                }
            }

            return nearestEnemy;
        }

        private static Vector3 GetUnitPosition(Unit unit)
        {
            // mainRig отражает фактическое положение тела рэгдолла лучше корневого Transform.
            if (unit.data != null && unit.data.mainRig != null)
            {
                return unit.data.mainRig.position;
            }

            return unit.transform.position;
        }

        private EnemySnapshot[] BuildEnemySnapshots(Unit playerUnit, Vector3 playerPosition)
        {
            List<Unit> enemies = new List<Unit>();
            foreach (Unit candidate in _cachedUnits)
            {
                if (candidate == null ||
                    candidate == playerUnit ||
                    IsDead(candidate) ||
                    candidate.Team == playerUnit.Team)
                {
                    continue;
                }
                enemies.Add(candidate);
            }

            enemies.Sort((left, right) =>
            {
                float leftDistance = (GetUnitPosition(left) - playerPosition).sqrMagnitude;
                float rightDistance = (GetUnitPosition(right) - playerPosition).sqrMagnitude;
                return leftDistance.CompareTo(rightDistance);
            });

            int count = Mathf.Min(EnemyTelemetrySlots, enemies.Count);
            EnemySnapshot[] snapshots = new EnemySnapshot[count];
            for (int index = 0; index < count; index++)
            {
                Unit enemy = enemies[index];
                Vector3 position = GetUnitPosition(enemy);
                Vector3 velocity = GetVelocity(enemy);
                snapshots[index] = new EnemySnapshot
                {
                    runtime_index = enemy.RuntimeIndex,
                    x = position.x,
                    y = position.y,
                    z = position.z,
                    velocity_x = velocity.x,
                    velocity_y = velocity.y,
                    velocity_z = velocity.z,
                    health = GetHealth(enemy),
                    max_health = GetMaxHealth(enemy),
                    distance = Vector3.Distance(playerPosition, position)
                };
            }

            return snapshots;
        }

        private void SendTelemetry(
            Unit playerUnit,
            Vector3 playerPosition,
            Unit enemyUnit,
            int enemyCount)
        {
            try
            {
                Vector3 playerVelocity = GetVelocity(playerUnit);
                Vector3 playerForward = GetForward(playerUnit);
                EnemySnapshot[] enemySnapshots = BuildEnemySnapshots(playerUnit, playerPosition);
                TelemetryPacket packet = new TelemetryPacket
                {
                    sequence = _sequence++,
                    time_scale = Time.timeScale,
                    has_enemy = enemyUnit != null,
                    enemy_count = enemyCount,
                    player_dead = IsDead(playerUnit),
                    player_runtime_index = playerUnit.RuntimeIndex,
                    player_health = GetHealth(playerUnit),
                    player_max_health = GetMaxHealth(playerUnit),
                    player_grounded = playerUnit.data != null && playerUnit.data.isGrounded,
                    player_x = playerPosition.x,
                    player_y = playerPosition.y,
                    player_z = playerPosition.z,
                    player_velocity_x = playerVelocity.x,
                    player_velocity_y = playerVelocity.y,
                    player_velocity_z = playerVelocity.z,
                    player_forward_x = playerForward.x,
                    player_forward_y = playerForward.y,
                    player_forward_z = playerForward.z,
                    player_speed = playerVelocity.magnitude,
                    player_height = playerPosition.y,
                    attack_ready = Time.unscaledTime - _lastAttackTime > 0.55f,
                    last_attack_age = Mathf.Clamp(Time.unscaledTime - _lastAttackTime, 0.0f, 10.0f),
                    demo_recording = _demoRecording,
                    human_action = InferHumanAction(),
                    enemies = enemySnapshots
                };

                if (enemyUnit != null)
                {
                    Vector3 enemyPosition = GetUnitPosition(enemyUnit);
                    Vector3 enemyVelocity = GetVelocity(enemyUnit);
                    Vector3 toEnemy = enemyPosition - playerPosition;
                    Vector3 planarToEnemy = new Vector3(toEnemy.x, 0.0f, toEnemy.z);
                    Vector3 planarForward = new Vector3(playerForward.x, 0.0f, playerForward.z).normalized;
                    Vector3 planarRight = new Vector3(planarForward.z, 0.0f, -planarForward.x);
                    float planarDistance = Mathf.Max(planarToEnemy.magnitude, 0.001f);
                    Vector3 planarDirection = planarToEnemy / planarDistance;
                    packet.enemy_x = enemyPosition.x;
                    packet.enemy_y = enemyPosition.y;
                    packet.enemy_z = enemyPosition.z;
                    packet.enemy_health = GetHealth(enemyUnit);
                    packet.enemy_max_health = GetMaxHealth(enemyUnit);
                    packet.enemy_runtime_index = enemyUnit.RuntimeIndex;
                    packet.enemy_velocity_x = enemyVelocity.x;
                    packet.enemy_velocity_y = enemyVelocity.y;
                    packet.enemy_velocity_z = enemyVelocity.z;
                    packet.enemy_speed = enemyVelocity.magnitude;
                    packet.enemy_distance = Vector3.Distance(playerPosition, enemyPosition);
                    packet.enemy_forward_dot = Vector3.Dot(planarForward, planarDirection);
                    packet.enemy_side_dot = Vector3.Dot(planarRight, planarDirection);
                }

                _lastTelemetryPacket = packet;
                _terminalPacketSent = packet.player_dead || packet.enemy_count <= 0;
                SendPacket(packet);
            }
            catch (Exception exception)
            {
                Logger.LogWarning($"UDP telemetry error: {exception.Message}");
            }
        }

        private void SendTerminalPacketOnPossessionLost()
        {
            if (_lastTelemetryPacket == null || _terminalPacketSent)
            {
                return;
            }

            try
            {
                int enemyCount;
                Unit enemyUnit = FindNearestEnemy(
                    _lastPlayerTeam,
                    _lastPossessedUnit,
                    _lastPlayerPosition,
                    out enemyCount,
                    true);
                _lastTelemetryPacket.sequence = _sequence++;
                _lastTelemetryPacket.time_scale = Time.timeScale;
                _lastTelemetryPacket.has_enemy = enemyUnit != null;
                _lastTelemetryPacket.enemy_count = enemyCount;
                _lastTelemetryPacket.player_dead = enemyCount > 0;
                _lastTelemetryPacket.enemy_runtime_index =
                    enemyUnit != null ? enemyUnit.RuntimeIndex : -1;
                if (enemyUnit != null)
                {
                    Vector3 enemyPosition = GetUnitPosition(enemyUnit);
                    _lastTelemetryPacket.enemy_x = enemyPosition.x;
                    _lastTelemetryPacket.enemy_y = enemyPosition.y;
                    _lastTelemetryPacket.enemy_z = enemyPosition.z;
                    _lastTelemetryPacket.enemy_health = GetHealth(enemyUnit);
                    _lastTelemetryPacket.enemy_max_health = GetMaxHealth(enemyUnit);
                }
                SendPacket(_lastTelemetryPacket);
                _terminalPacketSent = true;
            }
            catch (Exception exception)
            {
                Logger.LogWarning($"UDP terminal telemetry error: {exception.Message}");
            }
        }

        private void SendPacket(TelemetryPacket packet)
        {
            byte[] payload = Encoding.UTF8.GetBytes(JsonUtility.ToJson(packet));
            _udpClient.Send(payload, payload.Length, _telemetryEndpoint);
        }

        private void PollCommands()
        {
            if (_commandReceiver == null)
            {
                return;
            }

            try
            {
                while (_commandReceiver.Available > 0)
                {
                    IPEndPoint sender = null;
                    byte[] payload = _commandReceiver.Receive(ref sender);
                    ActionCommand command = JsonUtility.FromJson<ActionCommand>(
                        Encoding.UTF8.GetString(payload));
                    _latestCommand = command;
                    _lastCommandTime = Time.unscaledTime;
                    _requestedTimeScale = Mathf.Clamp(
                        command.time_scale,
                        0.25f,
                        MaxTrainingTimeScale);
                    if (command.restart && !_restartInProgress)
                    {
                        StartCoroutine(RestartBattle(command));
                    }
                }
            }
            catch (SocketException exception)
            {
                if (exception.SocketErrorCode != SocketError.WouldBlock)
                {
                    Logger.LogWarning($"UDP command error: {exception.Message}");
                }
            }
            catch (Exception exception)
            {
                Logger.LogWarning($"UDP command error: {exception.Message}");
            }
        }

        private void ApplyLatestCommand()
        {
            if (_latestCommand == null ||
                Time.unscaledTime - _lastCommandTime > CommandTimeout)
            {
                ReleaseDirectControl();
                return;
            }

            Unit playerUnit;
            if (!TryGetPossessedUnit(out playerUnit) || IsDead(playerUnit))
            {
                ReleaseDirectControl();
                return;
            }

            GeneralInput input = playerUnit.Input;
            if (input == null)
            {
                input = playerUnit.GetComponentInChildren<GeneralInput>();
            }
            if (input == null)
            {
                return;
            }

            if (_controlledInput != null && _controlledInput != input)
            {
                ReleaseDirectControl();
            }

            _controlledInput = input;
            input.hasControl = false;
            input.inputDirection = GetMovement(
                _latestCommand.action,
                playerUnit,
                _nearestEnemy,
                _latestCommand.sequence);
            AimAtEnemy(input, playerUnit, _nearestEnemy);

            if (ShouldAttack(_latestCommand.action) &&
                _latestCommand.sequence != _lastAttackCommandSequence)
            {
                _lastAttackCommandSequence = _latestCommand.sequence;
                if (AttackNearestEnemy(playerUnit, _nearestEnemy, input))
                {
                    _lastAttackTime = Time.unscaledTime;
                }
            }
        }

        private IEnumerator RestartBattle(ActionCommand command)
        {
            _restartInProgress = true;
            ReleaseDirectControl();
            yield return new WaitForSecondsRealtime(RestartDelay);

            BaseGameMode gameMode = GetCurrentGameMode();
            if (gameMode == null)
            {
                Logger.LogWarning("Автоперезапуск пропущен: игровой режим не найден.");
                _restartInProgress = false;
                yield break;
            }

            RestartMatchMethod.Invoke(gameMode, null);
            yield return WaitForPlacement(gameMode);

            if (!CanStartGame(gameMode))
            {
                Logger.LogWarning("Автоперезапуск остановлен: расстановка юнитов не завершилась.");
                _restartInProgress = false;
                yield break;
            }

            if (!BothTeamsHaveLivingUnits())
            {
                Logger.LogWarning("Автоперезапуск остановлен: после placement одна из команд пуста.");
                _restartInProgress = false;
                yield break;
            }

            ApplyEnemyHealthScale(command.enemy_health_scale);
            gameMode.StartGame();
            yield return new WaitForSecondsRealtime(0.35f);

            float timeoutAt = Time.unscaledTime + RestartTimeout;
            Unit playerUnit = FindPlayerUnit();
            while (playerUnit == null && Time.unscaledTime < timeoutAt)
            {
                yield return null;
                playerUnit = FindPlayerUnit();
            }

            if (playerUnit != null && _possessController != null)
            {
                _terminalPacketSent = false;
                _lastTelemetryPacket = null;
                _possessController.EnterUnit(playerUnit);
                Logger.LogInfo(
                    $"Автоперезапуск готов. Curriculum stage={command.curriculum_stage}; " +
                    $"врагов={command.enemy_limit}; HP=x{command.enemy_health_scale:0.##}; " +
                    $"дистанция={command.enemy_distance:0.#}.");
            }
            else
            {
                Logger.LogWarning("Автоперезапуск завершен без possession: юнит игрока не найден.");
            }

            _restartInProgress = false;
        }

        private static BaseGameMode GetCurrentGameMode()
        {
            GameModeService service = ServiceLocator.GetService<GameModeService>();
            return service != null ? service.CurrentGameMode : null;
        }

        private static bool CanStartGame(BaseGameMode gameMode)
        {
            return (bool)CanStartGameMethod.Invoke(gameMode, null);
        }

        private static IEnumerator WaitForPlacement(BaseGameMode gameMode)
        {
            float timeoutAt = Time.unscaledTime + RestartTimeout;
            while (!CanStartGame(gameMode) && Time.unscaledTime < timeoutAt)
            {
                yield return null;
            }
        }

        private void ApplyEnemyHealthScale(float scale)
        {
            Team enemyTeam = TeamUtlity.GetOtherTeam(_lastPlayerTeam);
            foreach (Unit unit in UnityEngine.Object.FindObjectsOfType<Unit>())
            {
                if (unit == null || unit.Team != enemyTeam || unit.data == null)
                {
                    continue;
                }
                unit.data.maxHealth *= Mathf.Max(scale, 0.1f);
                unit.data.health = unit.data.maxHealth;
            }
        }

        private bool BothTeamsHaveLivingUnits()
        {
            Team enemyTeam = TeamUtlity.GetOtherTeam(_lastPlayerTeam);
            bool playerFound = false;
            bool enemyFound = false;
            foreach (Unit unit in UnityEngine.Object.FindObjectsOfType<Unit>())
            {
                if (unit == null || IsDead(unit))
                {
                    continue;
                }
                playerFound |= unit.Team == _lastPlayerTeam;
                enemyFound |= unit.Team == enemyTeam;
            }
            return playerFound && enemyFound;
        }

        private Unit FindPlayerUnit()
        {
            Unit closest = null;
            float closestSqrDistance = float.PositiveInfinity;
            foreach (Unit unit in UnityEngine.Object.FindObjectsOfType<Unit>())
            {
                if (unit == null || IsDead(unit) || unit.Team != _lastPlayerTeam)
                {
                    continue;
                }
                float sqrDistance = (GetUnitPosition(unit) - _lastPlayerPosition).sqrMagnitude;
                if (sqrDistance < closestSqrDistance)
                {
                    closest = unit;
                    closestSqrDistance = sqrDistance;
                }
            }
            return closest;
        }

        private static int InferHumanAction()
        {
            bool forward = Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.UpArrow);
            bool left = Input.GetKey(KeyCode.A) || Input.GetKey(KeyCode.LeftArrow);
            bool right = Input.GetKey(KeyCode.D) || Input.GetKey(KeyCode.RightArrow);
            bool back = Input.GetKey(KeyCode.S) || Input.GetKey(KeyCode.DownArrow);
            bool attack = Input.GetMouseButton(0);

            if (attack)
            {
                if (back)
                {
                    return 9; // retreat_attack
                }
                if (left)
                {
                    return 7; // left_attack
                }
                if (right)
                {
                    return 8; // right_attack
                }
                if (forward)
                {
                    return 6; // approach_attack
                }
                return 5; // attack
            }
            if (forward)
            {
                return 1; // approach
            }
            if (left)
            {
                return 2; // strafe_left
            }
            if (right)
            {
                return 3; // strafe_right
            }
            if (back)
            {
                return 4; // retreat
            }
            return 0; // idle
        }

        private static Vector3 GetMovement(
            int action,
            Unit playerUnit,
            Unit enemyUnit,
            int sequence)
        {
            switch (action)
            {
                case 1: // approach
                case 6: // approach_attack
                    return Vector3.forward;
                case 2: // strafe_left
                    return (Vector3.forward + Vector3.left).normalized;
                case 3: // strafe_right
                    return (Vector3.forward + Vector3.right).normalized;
                case 4: // retreat
                    return Vector3.back;
                case 7: // left_attack
                    return (Vector3.forward + Vector3.left).normalized;
                case 8: // right_attack
                    return (Vector3.forward + Vector3.right).normalized;
                case 9: // retreat_attack
                    return Vector3.back;
                case 10: // hold_range
                    return GetHoldRangeMovement(playerUnit, enemyUnit);
                case 11: // circle_left
                    return (Vector3.left + Vector3.forward * 0.35f).normalized;
                case 12: // circle_right
                    return (Vector3.right + Vector3.forward * 0.35f).normalized;
                default:
                    return Vector3.zero;
            }
        }

        private static bool ShouldAttack(int action)
        {
            return action >= 5 && action <= 9;
        }

        private static Vector3 GetHoldRangeMovement(Unit playerUnit, Unit enemyUnit)
        {
            if (playerUnit == null || enemyUnit == null)
            {
                return Vector3.zero;
            }

            float distance = Vector3.Distance(
                GetUnitPosition(playerUnit),
                GetUnitPosition(enemyUnit));
            if (distance > 2.4f)
            {
                return Vector3.forward;
            }
            if (distance < 1.25f)
            {
                return Vector3.back;
            }
            return Vector3.zero;
        }

        private static void AimAtEnemy(GeneralInput input, Unit playerUnit, Unit enemyUnit)
        {
            if (enemyUnit == null)
            {
                return;
            }

            Vector3 direction = GetUnitPosition(enemyUnit) - GetUnitPosition(playerUnit);
            direction.y = 0.0f;
            if (direction.sqrMagnitude > 0.001f)
            {
                input.SetRotation(Quaternion.LookRotation(direction.normalized));
            }
        }

        private static bool AttackNearestEnemy(Unit playerUnit, Unit enemyUnit, GeneralInput input)
        {
            if (enemyUnit == null ||
                enemyUnit.data == null ||
                enemyUnit.data.mainRig == null)
            {
                return false;
            }

            WeaponHandler weaponHandler = playerUnit.WeaponHandler;
            if (weaponHandler == null)
            {
                weaponHandler = playerUnit.GetComponentInChildren<WeaponHandler>();
            }
            if (weaponHandler == null)
            {
                return false;
            }

            Vector3 enemyPosition = enemyUnit.data.mainRig.position;
            Vector3 direction = (enemyPosition - GetUnitPosition(playerUnit)).normalized;
            bool previousHasControl = input.hasControl;
            input.hasControl = true;
            weaponHandler.Attack(
                enemyPosition,
                enemyUnit.data.mainRig,
                direction,
                WeaponHandler.ForceWeapon.None);
            input.hasControl = previousHasControl;
            return true;
        }

        private void ReleaseDirectControl()
        {
            if (_controlledInput == null)
            {
                return;
            }

            _controlledInput.inputDirection = Vector3.zero;
            _controlledInput.hasControl = true;
            _controlledInput = null;
        }

        private static bool IsDead(Unit unit)
        {
            return unit == null ||
                   unit.dead ||
                   (unit.data != null && (unit.data.Dead || unit.data.health <= 0.0f));
        }

        private static float GetHealth(Unit unit)
        {
            return unit != null && unit.data != null ? unit.data.health : 0.0f;
        }

        private static float GetMaxHealth(Unit unit)
        {
            return unit != null && unit.data != null ? unit.data.maxHealth : 0.0f;
        }

        private static Vector3 GetVelocity(Unit unit)
        {
            return unit != null && unit.data != null
                ? unit.data.currentVelocity
                : Vector3.zero;
        }

        private static Vector3 GetForward(Unit unit)
        {
            return unit != null &&
                unit.data != null &&
                unit.data.characterForwardObject != null
                ? unit.data.characterForwardObject.forward
                : unit.transform.forward;
        }

        private void ToggleTimeScale()
        {
            _isAccelerated = !_isAccelerated;
            Time.timeScale = _isAccelerated ? AcceleratedTimeScale : _normalTimeScale;

            // Стабильный режим: шаг физической симуляции не укрупняется при ускорении.
            Time.fixedDeltaTime = _normalFixedDeltaTime;

            Logger.LogInfo(
                $"Скорость времени: x{Time.timeScale:0.##}; fixedDeltaTime: {Time.fixedDeltaTime:0.###}.");
        }

        private void OnDestroy()
        {
            ReleaseDirectControl();
            Time.timeScale = _normalTimeScale;
            Time.fixedDeltaTime = _normalFixedDeltaTime;

            if (_udpClient != null)
            {
                _udpClient.Close();
                _udpClient = null;
            }

            if (_commandReceiver != null)
            {
                _commandReceiver.Close();
                _commandReceiver = null;
            }
        }

        [Serializable]
        public sealed class ActionCommand
        {
            public int sequence;
            public int action;
            public bool restart;
            public float time_scale = 1.0f;
            public int curriculum_stage;
            public int enemy_limit = 1;
            public float enemy_health_scale = 1.0f;
            public float enemy_distance = 10.0f;
        }

        [Serializable]
        public sealed class TelemetryPacket
        {
            public int sequence;
            public float time_scale;
            public bool has_enemy;
            public int enemy_count;
            public bool player_dead;
            public float player_health;
            public float player_max_health;
            public bool player_grounded;
            public float player_x;
            public float player_y;
            public float player_z;
            public float player_velocity_x;
            public float player_velocity_y;
            public float player_velocity_z;
            public float player_forward_x;
            public float player_forward_y;
            public float player_forward_z;
            public float player_speed;
            public float player_height;
            public float enemy_x;
            public float enemy_y;
            public float enemy_z;
            public float enemy_health;
            public float enemy_max_health;
            public float enemy_velocity_x;
            public float enemy_velocity_y;
            public float enemy_velocity_z;
            public float enemy_speed;
            public float enemy_distance;
            public float enemy_forward_dot;
            public float enemy_side_dot;
            public int player_runtime_index;
            public int enemy_runtime_index;
            public bool attack_ready;
            public float last_attack_age;
            public bool demo_recording;
            public int human_action = -1;
            public EnemySnapshot[] enemies;
        }

        [Serializable]
        public sealed class EnemySnapshot
        {
            public int runtime_index;
            public float x;
            public float y;
            public float z;
            public float velocity_x;
            public float velocity_y;
            public float velocity_z;
            public float health;
            public float max_health;
            public float distance;
        }
    }
}
