from pulp import *


def solve_ilp_graph(graph, time_limit=300):
    """
    Точне розв'язання задачі методом цілочисельного лінійного програмування.

    Формулювання:
    - Змінні: y[j] = 1 якщо склад відкритий
              flow[u,v,k] = скільки товару для магазину k йде по ребру (u,v)

    Мета: мінімізувати вартість відкриття + вартість транспортування

    Обмеження:
    - Збереження потоку (що прийшло = що вийшло)
    - Місткість складів
    - Потужність виробників
    - Задоволення попиту магазинів

    ✅ ВИПРАВЛЕННЯ: Правильне обмеження на місткість складів
    """

    print("\n" + "=" * 70)
    print("ТОЧНИЙ МЕТОД (ILP)")
    print("=" * 70)

    # ===== СТВОРЕННЯ МОДЕЛІ =====
    model = LpProblem("Logistics_Network_Routing", LpMinimize)

    # ===== ІНДЕКСИ =====
    n_producers = len(graph.producers)
    n_warehouses = len(graph.warehouses)
    n_stores = len(graph.stores)

    # Всі вузли
    producer_ids = [p.id for p in graph.producers]
    warehouse_ids = [len(graph.producers) + w.id for w in graph.warehouses]
    store_ids = [len(graph.producers) + len(graph.warehouses) + s.id for s in graph.stores]
    all_nodes = producer_ids + warehouse_ids + store_ids


    # ===== ЗМІННІ =====

    # y[j] = 1 якщо склад j відкритий
    y = {}
    for w in graph.warehouses:
        y[w.id] = LpVariable(f"y_warehouse_{w.id}", cat='Binary')

    # flow[u,v,s] = скільки товару для магазину s йде по ребру (u,v)
    flow = {}
    for (u, v), edge in graph.edges.items():
        for store in graph.stores:
            flow[(u, v, store.id)] = LpVariable(
                f"flow_{u}_{v}_store_{store.id}",
                lowBound=0,
                cat='Continuous'
            )


    # ===== ЦІЛЬОВА ФУНКЦІЯ =====

    # Вартість відкриття складів
    opening_cost = lpSum([graph.warehouses[w_id].opening_cost * y[w_id]
                          for w_id in range(n_warehouses)])

    # Вартість транспортування
    transport_cost = lpSum([
        graph.edges[(u, v)].get_cost(1) * flow[(u, v, s_id)]
        for (u, v) in graph.edges
        for s_id in range(n_stores)
    ])

    model += opening_cost + transport_cost, "Total_Cost"

    # ===== ОБМЕЖЕННЯ =====

    constraint_count = 0

    # ОБМЕЖЕННЯ 1: Збереження потоку
    # Для кожного вузла (крім виробників і магазинів): вхідний потік = вихідний потік
    for store in graph.stores:
        store_id = len(graph.producers) + len(graph.warehouses) + store.id

        for node in warehouse_ids:
            # Потік що ВХОДИТЬ у вузол
            incoming = lpSum([
                flow[(u, node, store.id)]
                for u in all_nodes
                if (u, node) in graph.edges
            ])

            # Потік що ВИХОДИТЬ з вузла
            outgoing = lpSum([
                flow[(node, v, store.id)]
                for v in all_nodes
                if (node, v) in graph.edges
            ])

            # Збереження потоку
            model += incoming == outgoing, f"Flow_Conservation_node_{node}_store_{store.id}"
            constraint_count += 1

    # ОБМЕЖЕННЯ 2: Виробники постачають товар
    for producer in graph.producers:
        for store in graph.stores:
            # Потік що ВИХОДИТЬ з виробника для цього магазину
            outgoing = lpSum([
                flow[(producer.id, v, store.id)]
                for v in all_nodes
                if (producer.id, v) in graph.edges
            ])

            # Для виробників немає вхідного потоку (вони джерела)
            # Вихідний потік може бути від 0 до demand магазину
            model += outgoing >= 0, f"Producer_{producer.id}_store_{store.id}_min"
            model += outgoing <= store.demand, f"Producer_{producer.id}_store_{store.id}_max"
            constraint_count += 2

    # ОБМЕЖЕННЯ 3: Магазини отримують товар
    for store in graph.stores:
        store_id = len(graph.producers) + len(graph.warehouses) + store.id

        # Потік що ВХОДИТЬ у магазин (від усіх виробників разом)
        incoming = lpSum([
            flow[(u, store_id, store.id)]
            for u in all_nodes
            if (u, store_id) in graph.edges
        ])

        # Має дорівнювати попиту
        model += incoming == store.demand, f"Store_{store.id}_demand"
        constraint_count += 1

        # З магазину не виходить потік
        for v in all_nodes:
            if (store_id, v) in graph.edges:
                model += flow[(store_id, v, store.id)] == 0, f"Store_{store.id}_no_outflow_{v}"
                constraint_count += 1

    # ОБМЕЖЕННЯ 4: Потужність виробників
    for producer in graph.producers:
        # Сумарний потік з виробника по всіх магазинах
        total_outflow = lpSum([
            flow[(producer.id, v, s.id)]
            for v in all_nodes
            if (producer.id, v) in graph.edges
            for s in graph.stores
        ])

        model += total_outflow <= producer.capacity, f"Producer_{producer.id}_capacity"
        constraint_count += 1

    # ✅ ОБМЕЖЕННЯ 5: Місткість складів (ВИПРАВЛЕНЕ!)
    #
    # КЛЮЧОВЕ ПИТАННЯ: Що означає "місткість складу"?
    #
    # Варіант A: Максимальний обсяг товару, що може ОДНОЧАСНО бути на складі
    #            (тобто сума всіх товарів які проходять через склад)
    #
    # Варіант B: Максимальний обсяг товару для ОДНОГО магазину
    #            (тобто кожен магазин рахується окремо)
    #
    # ПРАВИЛЬНА ІНТЕРПРЕТАЦІЯ: Варіант A
    # Склад має фізичну місткість, і якщо через нього йде товар для 3 магазинів
    # (по 100 тонн кожен), то загальне навантаження = 300 тонн
    #
    # АЛЕ: якщо один і той же товар проходить через склад ДВІЧІ в маршруті
    # (наприклад P0→W1→W2→W1→S3), то це означає що фізично товар
    # заходить на склад W1, виходить, і потім знову заходить - це нереалістично!
    #
    # Тому правильне обмеження: сума потоків ЧЕРЕЗ склад <= capacity
    # Але ми маємо гарантувати що немає циклів (товар не повертається)

    for warehouse in graph.warehouses:
        w_node = len(graph.producers) + warehouse.id

        # Сумарний ВХІДНИЙ потік через склад (для всіх магазинів)
        # Це фізичний обсяг товару що надходить на склад
        total_incoming_flow = lpSum([
            flow[(u, w_node, s.id)]
            for u in all_nodes
            if (u, w_node) in graph.edges
            for s in graph.stores
        ])

        # Сумарний ВИХІДНИЙ потік через склад (для всіх магазинів)
        # Це фізичний обсяг товару що виходить зі складу
        total_outgoing_flow = lpSum([
            flow[(w_node, v, s.id)]
            for v in all_nodes
            if (w_node, v) in graph.edges
            for s in graph.stores
        ])

        # Через збереження потоку: incoming = outgoing
        # Тому місткість можна обмежити будь-яким з них

        # Big-M constraint: потік тільки якщо склад відкритий
        M = sum(s.demand for s in graph.stores)  # достатньо великий

        model += total_incoming_flow <= M * y[warehouse.id], \
            f"Warehouse_{warehouse.id}_open_constraint"
        constraint_count += 1

        # ✅ КЛЮЧОВЕ ОБМЕЖЕННЯ: Місткість складу
        # Обмежуємо вхідний потік (= вихідний через збереження)
        model += total_incoming_flow <= warehouse.capacity, \
            f"Warehouse_{warehouse.id}_capacity"
        constraint_count += 1

    # ОБМЕЖЕННЯ 6: Потік через ребро тільки якщо склад відкритий
    # (для ребер що входять/виходять зі складу)
    for warehouse in graph.warehouses:
        w_node = len(graph.producers) + warehouse.id

        # Вхідні ребра
        for u in all_nodes:
            if (u, w_node) in graph.edges:
                for store in graph.stores:
                    M = store.demand
                    model += flow[(u, w_node, store.id)] <= M * y[warehouse.id], \
                        f"Flow_into_warehouse_{warehouse.id}_from_{u}_store_{store.id}"
                    constraint_count += 1

        # Вихідні ребра
        for v in all_nodes:
            if (w_node, v) in graph.edges:
                for store in graph.stores:
                    M = store.demand
                    model += flow[(w_node, v, store.id)] <= M * y[warehouse.id], \
                        f"Flow_from_warehouse_{warehouse.id}_to_{v}_store_{store.id}"
                    constraint_count += 1


    # ===== РОЗВ'ЯЗАННЯ =====

    print(f"\n⏳ Розв'язування ILP (ліміт часу: {time_limit} сек)...")
    print("   Це може зайняти кілька хвилин...")

    # Налаштування solver
    solver = PULP_CBC_CMD(
        msg=False,  # виводити прогрес
        timeLimit=time_limit,
    )

    # Розв'язати
    status = model.solve(solver)

    # ===== ОБРОБКА РЕЗУЛЬТАТУ =====

    if status != LpStatusOptimal and status != LpStatusNotSolved:
        print(f"\n❌ Розв'язок не знайдено! Status: {LpStatus[status]}")
        return None

    if status == LpStatusNotSolved:
        print(f"\nЧас вичерпано, але є наближений розв'язок")
    else:
        print(f"\nОптимальний розв'язок знайдено")

    # Отримати результати
    open_warehouses = []
    for w_id in range(n_warehouses):
        if value(y[w_id]) > 0.5:  # округлюємо
            open_warehouses.append(w_id)

    # Обчислити вартості
    opening_cost_value = sum(
        graph.warehouses[w_id].opening_cost
        for w_id in open_warehouses
    )

    transport_cost_value = sum(
        graph.edges[(u, v)].get_cost(1) * value(flow[(u, v, s_id)])
        for (u, v) in graph.edges
        for s_id in range(n_stores)
        if value(flow[(u, v, s_id)]) and value(flow[(u, v, s_id)]) > 0.01  # якщо є потік
    )

    total_cost = value(model.objective)

    # Витягти маршрути (для візуалізації)
    routes = extract_routes(graph, flow, open_warehouses)

    result = {
        'status': LpStatus[status],
        'total_cost': total_cost,
        'opening_cost': opening_cost_value,
        'transport_cost': transport_cost_value,
        'open_warehouses': open_warehouses,
        'routes': routes,
        'flow': flow  # зберігаємо для перевірки
    }

    return result


def extract_routes(graph, flow, open_warehouses):
    """
    Витягує маршрути з ILP розв'язку.
    """
    routes = {}

    for store in graph.stores:
        # Знайти всі ребра з потоком для цього магазину
        path_edges = []

        for (u, v) in graph.edges:
            flow_val = value(flow[(u, v, store.id)])
            if flow_val and flow_val > 0.01:  # є потік
                path_edges.append((u, v, flow_val))

        # Відновити шлях
        if path_edges:
            # Знайти виробника (початок)
            producer_id = None
            for u, v, _ in path_edges:
                if u < len(graph.producers):  # це виробник
                    producer_id = u
                    break

            routes[store.id] = {
                'producer': producer_id,
                'edges': path_edges
            }

    return routes


def print_ilp_solution(result, graph):
    """
    Виводить результат ILP розв'язку.
    """
    if result is None:
        print("\n❌ Немає розв'язку для виведення")
        return

    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТ ILP")
    print("=" * 70)

    # Відкриті склади
    print(f"\nВідкриті склади ({len(result['open_warehouses'])}):")
    for w_id in result['open_warehouses']:
        warehouse = graph.warehouses[w_id]
        print(f"  Склад {w_id}: вартість = {warehouse.opening_cost:,} грн, "
              f"місткість = {warehouse.capacity} тонн")

    # ✅ ПЕРЕВІРКА: Обчислити навантаження на склади з ILP розв'язку
    print(f"\n✅ ПЕРЕВІРКА: Завантаження складів в ILP розв'язку:")

    from collections import defaultdict
    warehouse_load_ilp = defaultdict(float)

    # Рахуємо вхідний потік для кожного складу
    for warehouse in graph.warehouses:
        w_node = len(graph.producers) + warehouse.id

        total_flow = 0
        for u in range(len(graph.producers) + len(graph.warehouses) + len(graph.stores)):
            if (u, w_node) in graph.edges:
                for store in graph.stores:
                    flow_val = value(result['flow'][(u, w_node, store.id)])
                    if flow_val:
                        total_flow += flow_val

        warehouse_load_ilp[warehouse.id] = total_flow

        if warehouse.id in result['open_warehouses']:
            utilization = (total_flow / warehouse.capacity * 100) if warehouse.capacity > 0 else 0
            status = "✅" if total_flow <= warehouse.capacity + 0.01 else "❌ ПЕРЕВАНТАЖЕННЯ"
            print(f"  Склад {warehouse.id}: завантаження = {total_flow:.1f}/{warehouse.capacity} тонн "
                  f"({utilization:.1f}%) {status}")

    # Вартості
    print(f"\nПІДСУМОК:")
    print(f"  Вартість відкриття складів:  {result['opening_cost']:>15,.0f} грн")
    print(f"  Вартість транспортування:    {result['transport_cost']:>15,.0f} грн")
    print(f"  ЗАГАЛЬНА ВАРТІСТЬ (ILP):      {result['total_cost']:>15,.0f} грн")
    print("=" * 70)


def compare_ga_and_ilp(ga_solution, ga_graph, ilp_result, ilp_graph):
    """
    Порівнює результати ГА та ILP.

    ✅ ВИПРАВЛЕННЯ: Тепер правильно рахує навантаження складів в ГА
    """
    if ilp_result is None:
        print("\n⚠️  Неможливо порівняти - ILP не знайшов розв'язок")
        return

    print("\n" + "=" * 70)
    print("ПОРІВНЯННЯ РЕЗУЛЬТАТІВ")
    print("=" * 70)

    from collections import defaultdict

    # Вартості ГА
    ga_opening = sum(ga_graph.warehouses[i].opening_cost
                     for i, is_open in enumerate(ga_solution.open_warehouses)
                     if is_open)

    ga_transport = 0
    for store in ga_graph.stores:
        route_data = ga_solution.routes.get(store.id)
        if route_data and route_data['path']:
            path = route_data['path']
            for i in range(len(path) - 1):
                edge = ga_graph.get_edge(path[i], path[i + 1])
                if edge:
                    ga_transport += edge.get_cost(store.demand)

    ga_total = ga_opening + ga_transport

    # Вартості ILP
    ilp_total = ilp_result['total_cost']
    ilp_opening = ilp_result['opening_cost']
    ilp_transport = ilp_result['transport_cost']

    # Порівняння
    print(f"\n{'':30} {'ILP (оптимум)':>20} {'ГА (евристика)':>20} {'Різниця':>15}")
    print("-" * 90)

    print(f"{'Відкриття складів:':<30} {ilp_opening:>18,.0f} {ga_opening:>20,.0f} "
          f"{ga_opening - ilp_opening:>+14,.0f}")

    print(f"{'Транспортування:':<30} {ilp_transport:>18,.0f} {ga_transport:>20,.0f} "
          f"{ga_transport - ilp_transport:>+14,.0f}")

    print("-" * 90)
    print(f"{'ЗАГАЛЬНА ВАРТІСТЬ:':<30} {ilp_total:>18,.0f} {ga_total:>20,.0f} "
          f"{ga_total - ilp_total:>+14,.0f}")

    # Склади
    ga_open = set(i for i, is_open in enumerate(ga_solution.open_warehouses) if is_open)
    ilp_open = set(ilp_result['open_warehouses'])


    # ✅ ДЕТАЛЬНЕ ПОРІВНЯННЯ НАВАНТАЖЕННЯ СКЛАДІВ
    print(f"\n✅ ПОРІВНЯННЯ НАВАНТАЖЕННЯ СКЛАДІВ:")

    # Обчислити навантаження в ГА (ПРАВИЛЬНО - з використанням set)
    ga_warehouse_load = defaultdict(int)
    for store in ga_graph.stores:
        path = ga_solution.routes[store.id]['path']

        # Використовуємо set для унікальних складів
        warehouses_in_path = set()
        for node in path:
            if ga_graph.get_node_type(node) == 'warehouse':
                warehouse_idx = ga_graph.get_warehouse_id_from_node(node)
                warehouses_in_path.add(warehouse_idx)

        # Додаємо навантаження
        for warehouse_idx in warehouses_in_path:
            ga_warehouse_load[warehouse_idx] += store.demand

    # Обчислити навантаження в ILP
    ilp_warehouse_load = defaultdict(float)
    for warehouse in ilp_graph.warehouses:
        w_node = len(ilp_graph.producers) + warehouse.id

        total_flow = 0
        for u in range(len(ilp_graph.producers) + len(ilp_graph.warehouses) + len(ilp_graph.stores)):
            if (u, w_node) in ilp_graph.edges:
                for store in ilp_graph.stores:
                    if (u, w_node, store.id) in ilp_result['flow']:
                        flow_val = value(ilp_result['flow'][(u, w_node, store.id)])
                        if flow_val:
                            total_flow += flow_val

        ilp_warehouse_load[warehouse.id] = total_flow

    # Вивести порівняння
    all_warehouses = set(ga_open) | set(ilp_open)
    if all_warehouses:
        print(f"\n  {'Склад':<10} {'ILP навант.':<15} {'ГА навант.':<15} {'Різниця':<15} {'Статус'}")
        print("  " + "-" * 70)
        for w_id in sorted(all_warehouses):
            ilp_load = ilp_warehouse_load.get(w_id, 0)
            ga_load = ga_warehouse_load.get(w_id, 0)
            diff = ga_load - ilp_load
            capacity = ga_graph.warehouses[w_id].capacity

            # Перевірка перевантаження
            ilp_ok = "✅" if ilp_load <= capacity + 0.01 else "❌"
            ga_ok = "✅" if ga_load <= capacity else "❌"
            status = f"ILP:{ilp_ok} ГА:{ga_ok}"

            print(f"  {w_id:<10} {ilp_load:<15.1f} {ga_load:<15} {diff:>+14.1f} {status}")

    print("=" * 70)