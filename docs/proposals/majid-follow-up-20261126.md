# Follow-up for Majid

Draft only; not sent. Updated 1 December 2026.

## Message

Hi Dr Majid,

I followed up on your comments about the planning plugin. Planner selection now
works with ordinary Sync and stopped Async executors on the proposed core API.
Parking missions also run with ordinary Sync; their braking and parking logic
stay in the plugin. I prepared the core changes as separate reviewable patches.

The plugin has a shared observation format and reusable road scenarios with
BasicSim/CARLA adapters, independent checks and replay. The scenario observations
are scripted; these runs do not measure camera recognition.

Could we review two design choices?

1. Should the base observation types and common signal/crossing messages live in
   core, with detectors and behavior in plugins? We need to agree the field and
   capability names with the perception work.
2. Should core expose only a small scenario adapter interface, while scenario
   definitions, simulator adapters and evaluation stay in plugins?

For execution, the supported boundary is a stopped vehicle; Async workers must
also have exited. Please let me know if you need ROS planner replacement or
threaded parking missions as a next step. Those are not implemented yet.

## По-русски

Я доработал плагин по вашим замечаниям. Выбор планировщиков работает с обычными
Sync и остановленным Async на предложенном API ядра. Парковочные миссии теперь
тоже работают с обычным Sync; торможение и парковочная логика остались в плагине.
Изменения ядра подготовлены отдельными патчами для ревью.

Есть общий формат наблюдений и переиспользуемые дорожные сценарии с адаптерами
BasicSim/CARLA, отдельной оценкой результата и повторным запуском. Наблюдения
в этих сценариях задаются явно — это не оценка распознавания камерой.

Хотел бы согласовать два решения:

1. Какие общие типы наблюдений и capabilities размещаем в ядре? Нужно согласовать
   поля светофоров и переходов с работой по восприятию.
2. Оставляем в ядре только небольшой интерфейс сценариев, а их описание,
   адаптеры симуляторов и проверки — в плагинах?

Смена планировщика требует остановки машины, а для Async — завершения потоков.
Если нужны смена в ROS-процессах или парковочные миссии в Async, предлагаю
обсудить их как следующий этап. Они пока не реализованы.

## Scope

The recordings mention preserving the choice of executors. They do not explicitly
assign distributed ROS worker replacement. That was an implementation extension
inferred during our earlier audit, not a verbatim requirement.

Core ownership, message semantics and scenario API placement remain proposals;
local tests cannot substitute for maintainer approval. Multi-producer fusion,
hardware-clock synchronization and ROS observation transport are not covered.
Race/parking and sensor-recognition runs still have separate tools from the
controlled-road scenario runner.

See [the current checks](../validation/majid-followup-20261201.md) and the
[29 November source audit](../validation/majid-audit-20261129.md).
