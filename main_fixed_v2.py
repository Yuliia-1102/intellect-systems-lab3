import random
import heapq
from typing import List, Tuple, Dict, Optional, Set
from collections import defaultdict, deque
from ilp_fixed import *


# ====================================================================================
# СТРУКТУРИ ДАНИХ ДЛЯ ГРАФУ
# ====================================================================================

class Node:
    """Базовий клас для вузла графу"""

    def __init__(self, node_id: int, node_type: str):
        self.id = node_id
        self.type = node_type  # 'producer', 'warehouse', 'store'

    def __repr__(self):
        return f"{self.type}_{self.id}"


class Producer(Node):
    """Виробник - джерело товарів"""

    def __init__(self, node_id: int, capacity: int):
        super().__init__(node_id, 'producer')
        self.capacity = capacity  # максимальна виробнича потужність

    def __repr__(self):
        return f"P{self.id}(cap={self.capacity})"


class Warehouse(Node):
    """Склад - проміжний вузол"""

    def __init__(self, node_id: int, opening_cost: int, capacity: int):
        super().__init__(node_id, 'warehouse')
        self.opening_cost = opening_cost  # вартість відкриття
        self.capacity = capacity  # максимальна пропускна спроможність

    def __repr__(self):
        return f"W{self.id}(cost={self.opening_cost}, cap={self.capacity})"


class Store(Node):
    """Магазин - кінцева точка доставки"""

    def __init__(self, node_id: int, demand: int):
        super().__init__(node_id, 'store')
        self.demand = demand  # потреба в товарі

    def __repr__(self):
        return f"S{self.id}(demand={self.demand})"


class Edge:
    """Ребро графу - з'єднання між вузлами"""

    def __init__(self, from_node: int, to_node: int, distance: int, cost_per_unit: int):
        self.from_node = from_node
        self.to_node = to_node
        self.distance = distance  # відстань (км)
        self.cost_per_unit = cost_per_unit  # вартість перевезення (грн/тонна*км)

    def get_cost(self, volume: int) -> float:
        """Обчислює вартість перевезення заданого обсягу"""
        return self.distance * self.cost_per_unit * volume

    def __repr__(self):
        return f"{self.from_node}->{self.to_node}(d={self.distance}, c={self.cost_per_unit})"


class LogisticsGraph:
    """Граф логістичної мережі"""

    def __init__(self):
        self.producers = []  # список виробників
        self.warehouses = []  # список складів
        self.stores = []  # список магазинів
        self.edges = {}  # словник ребер: (from, to) -> Edge
        self.adjacency = defaultdict(list)  # список суміжності для швидкого пошуку

    def add_producer(self, capacity: int) -> Producer:
        """Додає виробника до графу"""
        producer = Producer(len(self.producers), capacity)
        self.producers.append(producer)
        return producer

    def add_warehouse(self, opening_cost: int, capacity: int) -> Warehouse:
        """Додає склад до графу"""
        warehouse = Warehouse(len(self.warehouses), opening_cost, capacity)
        self.warehouses.append(warehouse)
        return warehouse

    def add_store(self, demand: int) -> Store:
        """Додає магазин до графу"""
        store = Store(len(self.stores), demand)
        self.stores.append(store)
        return store

    def add_edge(self, from_node: int, to_node: int, distance: int, cost_per_unit: int):
        """Додає ребро до графу"""
        edge = Edge(from_node, to_node, distance, cost_per_unit)
        self.edges[(from_node, to_node)] = edge
        self.adjacency[from_node].append(to_node)

    def get_edge(self, from_node: int, to_node: int) -> Optional[Edge]:
        """Отримує ребро між двома вузлами"""
        return self.edges.get((from_node, to_node))

    def get_neighbors(self, node: int) -> List[int]:
        """Отримує список сусідів вузла"""
        return self.adjacency[node]

    def get_node_type(self, node_id: int) -> str:
        """Визначає тип вузла за його ID"""
        if node_id < len(self.producers):
            return 'producer'
        elif node_id < len(self.producers) + len(self.warehouses):
            return 'warehouse'
        else:
            return 'store'

    def get_warehouse_id_from_node(self, node_id: int) -> int:
        """Перетворює глобальний ID вузла в індекс складу"""
        return node_id - len(self.producers)

    def get_node_id_from_warehouse(self, warehouse_idx: int) -> int:
        """Перетворює індекс складу в глобальний ID вузла"""
        return len(self.producers) + warehouse_idx

    def total_demand(self) -> int:
        """Обчислює загальний попит"""
        return sum(s.demand for s in self.stores)

    def total_capacity(self) -> int:
        """Обчислює загальну виробничу потужність"""
        return sum(p.capacity for p in self.producers)

    def __repr__(self):
        return (f"Graph(producers={len(self.producers)}, "
                f"warehouses={len(self.warehouses)}, "
                f"stores={len(self.stores)}, "
                f"edges={len(self.edges)})")


# ====================================================================================
# ГЕНЕРАЦІЯ ТЕСТОВОГО ГРАФУ
# ====================================================================================

def generate_logistics_graph(n_producers: int,
                             n_warehouses: int,
                             n_stores: int,
                             connectivity: float = 0.6,
                             seed: int = None) -> LogisticsGraph:
    """
    Генерує випадковий граф логістичної мережі.

    Параметри:
        n_producers: кількість виробників
        n_warehouses: кількість складів
        n_stores: кількість магазинів
        connectivity: ймовірність існування ребра (0.0-1.0)
        seed: seed для генератора випадкових чисел

    Повертає:
        LogisticsGraph: згенерований граф
    """
    if seed is not None:
        random.seed(seed)

    graph = LogisticsGraph()

    # ===== 1. Додати виробників =====
    for _ in range(n_producers):
        capacity = random.randint(300, 600)
        graph.add_producer(capacity)

    # ===== 2. Додати склади =====
    for _ in range(n_warehouses):
        opening_cost = random.randint(40000, 80000)
        capacity = random.randint(200, 500)
        graph.add_warehouse(opening_cost, capacity)

    # ===== 3. Додати магазини =====
    total_demand = 0
    for _ in range(n_stores):
        demand = random.randint(50, 150)
        graph.add_store(demand)
        total_demand += demand

    # ===== 4. Перевірити достатність потужностей =====
    if graph.total_capacity() < total_demand:
        # Якщо недостатньо - збільшуємо потужності виробників
        deficit = total_demand - graph.total_capacity()
        for producer in graph.producers:
            producer.capacity += deficit // n_producers + 50

    # ===== 5. Створити ребра =====

    # 5.1. Виробник -> Склад
    for producer in graph.producers:
        producer_id = producer.id
        for warehouse in graph.warehouses:
            warehouse_id = graph.get_node_id_from_warehouse(warehouse.id)
            if random.random() < connectivity:
                distance = random.randint(200, 800)
                cost = random.randint(3, 6)
                graph.add_edge(producer_id, warehouse_id, distance, cost)

    # 5.2. Склад -> Склад (проміжні маршрути)
    for w1 in graph.warehouses:
        w1_id = graph.get_node_id_from_warehouse(w1.id)
        for w2 in graph.warehouses:
            if w1.id != w2.id and random.random() < connectivity * 0.5:  # менша щільність
                w2_id = graph.get_node_id_from_warehouse(w2.id)
                distance = random.randint(100, 500)
                cost = random.randint(2, 5)
                graph.add_edge(w1_id, w2_id, distance, cost)

    # 5.3. Склад -> Магазин
    for warehouse in graph.warehouses:
        warehouse_id = graph.get_node_id_from_warehouse(warehouse.id)
        for store in graph.stores:
            store_id = len(graph.producers) + len(graph.warehouses) + store.id
            if random.random() < connectivity:
                distance = random.randint(50, 300)
                cost = random.randint(2, 5)
                graph.add_edge(warehouse_id, store_id, distance, cost)

    # ===== 6. Перевірка зв'язності =====
    def is_store_reachable(producer_id: int, store_id: int) -> bool:
        """BFS для перевірки чи досяжний магазин з виробника"""
        visited = set()
        queue = deque([producer_id])

        while queue:
            current = queue.popleft()
            if current == store_id:
                return True
            if current in visited:
                continue
            visited.add(current)

            for neighbor in graph.get_neighbors(current):
                if neighbor not in visited:
                    queue.append(neighbor)

        return False

    # Додати додаткові ребра для недосяжних магазинів
    for store in graph.stores:
        store_id = len(graph.producers) + len(graph.warehouses) + store.id
        reachable_from_any = any(is_store_reachable(p.id, store_id) for p in graph.producers)

        if not reachable_from_any:
            # З'єднати з випадковим складом
            warehouse = random.choice(graph.warehouses)
            warehouse_id = graph.get_node_id_from_warehouse(warehouse.id)
            distance = random.randint(50, 200)
            cost = random.randint(2, 4)
            graph.add_edge(warehouse_id, store_id, distance, cost)

            # Переконатися що склад досяжний з виробника
            producer = random.choice(graph.producers)
            if not is_store_reachable(producer.id, warehouse_id):
                distance = random.randint(200, 500)
                cost = random.randint(3, 5)
                graph.add_edge(producer.id, warehouse_id, distance, cost)

    return graph


# ====================================================================================
# ДОПОМІЖНІ ФУНКЦІЇ ДЛЯ РОБОТИ З ЦИКЛАМИ
# ====================================================================================

def has_cycle(path: List[int]) -> bool:
    """Перевіряє чи є цикли в шляху"""
    return len(path) != len(set(path))


def remove_cycles_from_path(path: List[int]) -> List[int]:
    """Видаляє цикли з шляху, залишаючи найкоротший варіант"""
    if not has_cycle(path):
        return path

    seen = {}
    clean_path = []

    for i, node in enumerate(path):
        if node in seen:
            # Знайшли цикл: видаляємо все між першим входженням і поточним
            first_occurrence = seen[node]
            clean_path = clean_path[:first_occurrence + 1]
            seen = {n: idx for idx, n in enumerate(clean_path)}
        else:
            clean_path.append(node)
            seen[node] = len(clean_path) - 1

    return clean_path


# ====================================================================================
# АЛГОРИТМИ ПОШУКУ ШЛЯХІВ
# ====================================================================================

def find_cheapest_path(graph: LogisticsGraph,
                       start: int,
                       end: int,
                       open_warehouses: List[int],
                       demand: int) -> Tuple[Optional[List[int]], float]:
    """
    Знаходить найдешевший шлях від start до end через відкриті склади.
    Використовує алгоритм Дейкстри.

    Параметри:
        graph: граф мережі
        start: початковий вузол (виробник)
        end: кінцевий вузол (магазин)
        open_warehouses: список індексів відкритих складів
        demand: обсяг товару (для обчислення вартості)

    Повертає:
        path: шлях [start, ..., end] або None
        cost: вартість шляху
    """
    # Ініціалізація
    distances = {node: float('inf') for node in range(
        len(graph.producers) + len(graph.warehouses) + len(graph.stores)
    )}
    distances[start] = 0
    previous = {}

    # Пріоритетна черга: (вартість, вузол)
    pq = [(0, start)]

    while pq:
        current_cost, current = heapq.heappop(pq)

        # Якщо дійшли до кінця
        if current == end:
            # Відновити шлях
            path = []
            node = end
            while node in previous:
                path.append(node)
                node = previous[node]
            path.append(start)
            path.reverse()
            return path, current_cost

        # Якщо знайшли кращий шлях
        if current_cost > distances[current]:
            continue

        # Перевірити всіх сусідів
        for neighbor in graph.get_neighbors(current):
            # Перевірка: чи можна йти через цей вузол?
            node_type = graph.get_node_type(neighbor)

            if node_type == 'warehouse':
                warehouse_idx = graph.get_warehouse_id_from_node(neighbor)
                if warehouse_idx not in open_warehouses:
                    continue  # склад закритий

            # Вартість ребра
            edge = graph.get_edge(current, neighbor)
            if edge is None:
                continue

            edge_cost = edge.get_cost(demand)
            new_cost = current_cost + edge_cost

            if new_cost < distances[neighbor]:
                distances[neighbor] = new_cost
                previous[neighbor] = current
                heapq.heappush(pq, (new_cost, neighbor))

    # Шлях не знайдено
    return None, float('inf')


def find_random_path(graph: LogisticsGraph,
                     start: int,
                     end: int,
                     open_warehouses: List[int],
                     max_length: int = 6) -> Optional[List[int]]:
    """
    Знаходить випадковий шлях від start до end.
    Використовується для генерації різноманітних рішень.
    """
    # BFS з випадковістю
    queue = deque([(start, [start])])
    visited = set()
    attempts = 0
    max_attempts = 1000

    while queue and attempts < max_attempts:
        attempts += 1
        current, path = queue.popleft()

        if current == end:
            if has_cycle(path):
                path = remove_cycles_from_path(path)
            return path

        if len(path) > max_length:
            continue

        if current in visited:
            continue
        visited.add(current)

        # Отримати сусідів та перемішати
        neighbors = list(graph.get_neighbors(current))
        random.shuffle(neighbors)

        for neighbor in neighbors:
            # Не додаємо якщо вже є в поточному шляху (запобігає циклам)
            if neighbor in path:
                continue

            # Перевірка складу
            node_type = graph.get_node_type(neighbor)
            if node_type == 'warehouse':
                warehouse_idx = graph.get_warehouse_id_from_node(neighbor)
                if warehouse_idx not in open_warehouses:
                    continue

            if neighbor not in visited:
                queue.append((neighbor, path + [neighbor]))

    # Якщо випадковий шлях не знайдено - використати Дейкстру
    path, _ = find_cheapest_path(graph, start, end, open_warehouses, demand=1)
    return path


# ====================================================================================
# КЛАС ХРОМОСОМИ (РІШЕННЯ З МАРШРУТАМИ)
# ====================================================================================

class RouteChromosome:
    """
    Хромосома для задачі з маршрутизацією.

    Структура:
        - open_warehouses: список відкритих складів [0, 1, 0, 1, ...]
        - routes: словник маршрутів для кожного магазину
            routes[store_id] = {
                'producer': id виробника,
                'path': [виробник, склад1, склад2, ..., магазин]
            }
        - fitness: вартість рішення
    """

    def __init__(self, graph: LogisticsGraph):
        self.graph = graph
        self.open_warehouses = []  # список 0 та 1
        self.routes = {}  # маршрути для магазинів
        self.fitness = float('inf')

    def copy(self):
        """Створює глибоку копію хромосоми"""
        new_chrom = RouteChromosome(self.graph)
        new_chrom.open_warehouses = self.open_warehouses.copy()
        new_chrom.routes = {k: v.copy() for k, v in self.routes.items()}
        new_chrom.fitness = self.fitness
        return new_chrom

    def get_open_warehouse_ids(self) -> List[int]:
        """Повертає список індексів відкритих складів"""
        return [i for i, is_open in enumerate(self.open_warehouses) if is_open == 1]


# ====================================================================================
# ГЕНЕРАЦІЯ ХРОМОСОМ
# ====================================================================================

def create_random_chromosome(graph: LogisticsGraph) -> RouteChromosome:
    """Створює випадкову хромосому"""
    chrom = RouteChromosome(graph)

    # 1. Випадково відкрити склади (мінімум 2)
    n_warehouses = len(graph.warehouses)
    n_open = random.randint(2, max(3, n_warehouses // 2))
    chrom.open_warehouses = [0] * n_warehouses

    open_indices = random.sample(range(n_warehouses), n_open)
    for idx in open_indices:
        chrom.open_warehouses[idx] = 1

    open_warehouse_ids = chrom.get_open_warehouse_ids()

    # 2. Для кожного магазину згенерувати маршрут
    for store in graph.stores:
        store_id = len(graph.producers) + len(graph.warehouses) + store.id

        # Випадковий виробник
        producer = random.choice(graph.producers)

        # Знайти шлях
        path = find_random_path(graph, producer.id, store_id,
                                open_warehouse_ids, max_length=5)

        if path is None:
            # Якщо шлях не знайдено - використати Дейкстру
            path, _ = find_cheapest_path(graph, producer.id, store_id,
                                         open_warehouse_ids, store.demand)

        chrom.routes[store.id] = {
            'producer': producer.id,
            'path': path if path else [producer.id, store_id]
        }

    return chrom


def create_greedy_chromosome(graph: LogisticsGraph) -> RouteChromosome:
    """
    Створює жадібну хромосому (відкриває найдешевші склади).
    """
    chrom = RouteChromosome(graph)

    # 1. Відкрити 40% найдешевших складів
    n_warehouses = len(graph.warehouses)
    n_open = max(2, int(n_warehouses * 0.4))

    # Сортувати склади за вартістю відкриття
    sorted_warehouses = sorted(enumerate(graph.warehouses),
                               key=lambda x: x[1].opening_cost)

    chrom.open_warehouses = [0] * n_warehouses
    for idx, _ in sorted_warehouses[:n_open]:
        chrom.open_warehouses[idx] = 1

    open_warehouse_ids = chrom.get_open_warehouse_ids()

    # 2. Для кожного магазину знайти найдешевший маршрут
    for store in graph.stores:
        store_id = len(graph.producers) + len(graph.warehouses) + store.id

        best_path = None
        best_cost = float('inf')
        best_producer = None

        # Спробувати всіх виробників
        for producer in graph.producers:
            path, cost = find_cheapest_path(graph, producer.id, store_id,
                                            open_warehouse_ids, store.demand)
            if path and cost < best_cost:
                best_cost = cost
                best_path = path
                best_producer = producer.id

        if best_path:
            chrom.routes[store.id] = {
                'producer': best_producer,
                'path': best_path
            }
        else:
            # Якщо шлях не знайдено - використати випадкового виробника
            producer = random.choice(graph.producers)
            chrom.routes[store.id] = {
                'producer': producer.id,
                'path': [producer.id, store_id]
            }

    return chrom


# ====================================================================================
# ОБЧИСЛЕННЯ НАВАНТАЖЕННЯ НА РЕСУРСИ
# ====================================================================================

def calculate_resource_loads(chrom: RouteChromosome, graph: LogisticsGraph) -> Tuple[Dict, Dict]:
    """
    Обчислює навантаження на виробників і склади.

    Повертає:
        producer_load: {producer_id: load}
        warehouse_load: {warehouse_id: load}
    """
    producer_load = defaultdict(int)
    warehouse_load = defaultdict(int)

    for store in graph.stores:
        route_data = chrom.routes.get(store.id)
        if not route_data or not route_data['path']:
            continue

        # Навантаження на виробника
        producer_id = route_data['producer']
        producer_load[producer_id] += store.demand

        # Навантаження на склади (кожен склад рахуємо ОДИН раз)
        path = route_data['path']
        warehouses_in_path = set()

        for node in path:
            if graph.get_node_type(node) == 'warehouse':
                warehouse_idx = graph.get_warehouse_id_from_node(node)
                warehouses_in_path.add(warehouse_idx)

        for warehouse_idx in warehouses_in_path:
            warehouse_load[warehouse_idx] += store.demand

    return dict(producer_load), dict(warehouse_load)


# ====================================================================================
# 🔥 ПОКРАЩЕНА ФУНКЦІЯ: ОБЧИСЛЕННЯ FITNESS З ВЕЛИКИМИ ШТРАФАМИ
# ====================================================================================

def calculate_fitness(chrom: RouteChromosome, graph: LogisticsGraph) -> float:
    """
    Обчислює загальну вартість рішення з ВЕЛИКИМИ штрафами.

    Штрафи збільшені в 10 разів щоб гарантувати що невалідні рішення
    завжди будуть гіршими за валідні.

    Вартість = Відкриття складів + Транспортування + ВЕЛИКІ ШТРАФИ
    """

    # ===== 1. ВАРТІСТЬ ВІДКРИТТЯ СКЛАДІВ =====
    opening_cost = 0
    for idx, is_open in enumerate(chrom.open_warehouses):
        if is_open:
            opening_cost += graph.warehouses[idx].opening_cost

    # ===== 2. ВАРТІСТЬ ТРАНСПОРТУВАННЯ =====
    transport_cost = 0

    for store in graph.stores:
        route_data = chrom.routes.get(store.id)
        if not route_data or not route_data['path']:
            continue

        path = route_data['path']

        # Рахуємо вартість кожного ребра
        for i in range(len(path) - 1):
            from_node = path[i]
            to_node = path[i + 1]

            edge = graph.get_edge(from_node, to_node)
            if edge:
                cost = edge.get_cost(store.demand)
                transport_cost += cost

    # ===== 3. ШТРАФИ (ЗБІЛЬШЕНІ В 10 РАЗІВ!) =====
    penalty = 0

    # 🔥 Штраф 3.1: Порожній або неправильний маршрут
    # ЗБІЛЬШЕНО: 10M → 100M
    for store in graph.stores:
        route_data = chrom.routes.get(store.id)
        if not route_data or not route_data['path'] or len(route_data['path']) < 2:
            penalty += 100_000_000

    # 🔥 Штраф 3.2: Маршрут через закритий склад
    # ЗБІЛЬШЕНО: 5M → 50M
    for store in graph.stores:
        route_data = chrom.routes.get(store.id)
        if not route_data or not route_data['path']:
            continue

        path = route_data['path']
        for node in path:
            node_type = graph.get_node_type(node)
            if node_type == 'warehouse':
                warehouse_idx = graph.get_warehouse_id_from_node(node)
                if not chrom.open_warehouses[warehouse_idx]:
                    penalty += 50_000_000

    # 🔥 Обчислюємо навантаження на ресурси
    producer_load, warehouse_load = calculate_resource_loads(chrom, graph)

    # 🔥 Штраф 3.3: Перевищення потужності виробників
    # ЗБІЛЬШЕНО: 1M на одиницю → 10M на одиницю
    for producer in graph.producers:
        load = producer_load.get(producer.id, 0)
        if load > producer.capacity:
            overload = load - producer.capacity
            penalty += overload * 10_000_000

    # 🔥 Штраф 3.4: Перевищення місткості складів
    # ЗБІЛЬШЕНО: 1M на одиницю → 10M на одиницю
    for warehouse in graph.warehouses:
        load = warehouse_load.get(warehouse.id, 0)
        if load > warehouse.capacity:
            overload = load - warehouse.capacity
            penalty += overload * 10_000_000

    # 🔥 Штраф 3.5: Неіснуючі ребра
    # ЗБІЛЬШЕНО: 3M → 30M
    for store in graph.stores:
        route_data = chrom.routes.get(store.id)
        if not route_data or not route_data['path']:
            continue

        path = route_data['path']
        for i in range(len(path) - 1):
            edge = graph.get_edge(path[i], path[i + 1])
            if edge is None:
                penalty += 30_000_000

    # 🔥 Штраф 3.6: Цикли в маршруті
    # ЗБІЛЬШЕНО: 8M → 80M
    for store in graph.stores:
        route_data = chrom.routes.get(store.id)
        if route_data and route_data['path']:
            if has_cycle(route_data['path']):
                penalty += 80_000_000

    # ===== ФІНАЛЬНА ВАРТІСТЬ =====
    total_cost = opening_cost + transport_cost + penalty
    return total_cost


# ====================================================================================
# 🔥 НОВА ФУНКЦІЯ: ВАЛІДАЦІЯ РІШЕННЯ
# ====================================================================================

def validate_solution(chrom: RouteChromosome, graph: LogisticsGraph) -> Tuple[bool, List[str]]:
    """
    ✅ НОВА ФУНКЦІЯ: Детальна перевірка валідності рішення.

    Повертає:
        is_valid: True якщо рішення валідне
        errors: список помилок
    """
    errors = []

    # 1. Перевірка маршрутів
    for store in graph.stores:
        route_data = chrom.routes.get(store.id)

        if not route_data:
            errors.append(f"❌ Магазин {store.id}: немає маршруту")
            continue

        path = route_data['path']

        if not path or len(path) < 2:
            errors.append(f"❌ Магазин {store.id}: порожній маршрут")
            continue

        # Перевірка циклів
        if has_cycle(path):
            errors.append(f"❌ Магазин {store.id}: цикл в маршруті {path}")

        # Перевірка ребер
        for i in range(len(path) - 1):
            edge = graph.get_edge(path[i], path[i + 1])
            if edge is None:
                errors.append(f"❌ Магазин {store.id}: неіснуюче ребро {path[i]}→{path[i + 1]}")

        # Перевірка відкритих складів
        for node in path:
            if graph.get_node_type(node) == 'warehouse':
                warehouse_idx = graph.get_warehouse_id_from_node(node)
                if not chrom.open_warehouses[warehouse_idx]:
                    errors.append(f"❌ Магазин {store.id}: використовує закритий склад W{warehouse_idx}")

    # 2. Перевірка навантаження
    producer_load, warehouse_load = calculate_resource_loads(chrom, graph)

    # Перевірка виробників
    for producer in graph.producers:
        load = producer_load.get(producer.id, 0)
        if load > producer.capacity:
            errors.append(f"❌ Виробник P{producer.id}: перевантаження {load}/{producer.capacity}")

    # Перевірка складів
    for warehouse in graph.warehouses:
        if chrom.open_warehouses[warehouse.id]:
            load = warehouse_load.get(warehouse.id, 0)
            if load > warehouse.capacity:
                errors.append(f"❌ Склад W{warehouse.id}: перевантаження {load}/{warehouse.capacity}")

    is_valid = len(errors) == 0
    return is_valid, errors


# ====================================================================================
# РЕМОНТ ХРОМОСОМИ
# ====================================================================================

def repair_chromosome(chrom: RouteChromosome, graph: LogisticsGraph) -> RouteChromosome:
    """
    ✅ ПОКРАЩЕНО: Виправляє хромосому, гарантуючи валідність.

    Виправляє:
    1. Відкриті склади (мінімум 2)
    2. Маршрути (ребра, склади, цикли)
    3. Перевантаження виробників
    4. Перевантаження складів
    """

    # ===== 1. ВИПРАВЛЕННЯ ВІДКРИТИХ СКЛАДІВ =====
    open_warehouse_ids = chrom.get_open_warehouse_ids()

    # Якщо немає відкритих - відкрити мінімум 2 найдешевших
    if len(open_warehouse_ids) < 2:
        cheapest = sorted(enumerate(graph.warehouses),
                          key=lambda x: x[1].opening_cost)[:2]
        for idx, _ in cheapest:
            chrom.open_warehouses[idx] = 1
        open_warehouse_ids = chrom.get_open_warehouse_ids()

    # ===== 2. ВИПРАВЛЕННЯ МАРШРУТІВ =====
    for store in graph.stores:
        store_id = len(graph.producers) + len(graph.warehouses) + store.id
        route_data = chrom.routes.get(store.id)

        # Якщо маршруту немає або він порожній
        if not route_data or not route_data['path']:
            # Створити новий маршрут
            producer = random.choice(graph.producers)
            path, _ = find_cheapest_path(graph, producer.id, store_id,
                                         open_warehouse_ids, store.demand)

            chrom.routes[store.id] = {
                'producer': producer.id,
                'path': path if path else [producer.id, store_id]
            }
            continue

        path = route_data['path']

        # Виправлення циклів
        if has_cycle(path):
            path = remove_cycles_from_path(path)
            chrom.routes[store.id]['path'] = path

        # Перевірка: чи всі ребра існують і склади відкриті
        path_valid = True

        # Перевірка ребер
        for i in range(len(path) - 1):
            edge = graph.get_edge(path[i], path[i + 1])
            if edge is None:
                path_valid = False
                break

        # Перевірка складів
        if path_valid:
            for node in path:
                node_type = graph.get_node_type(node)
                if node_type == 'warehouse':
                    warehouse_idx = graph.get_warehouse_id_from_node(node)
                    if warehouse_idx not in open_warehouse_ids:
                        path_valid = False
                        break

        # Якщо маршрут не валідний - перерахувати через Дейкстру
        if not path_valid:
            producer_id = route_data['producer']
            new_path, _ = find_cheapest_path(graph, producer_id, store_id,
                                             open_warehouse_ids, store.demand)

            if new_path:
                chrom.routes[store.id]['path'] = new_path
            else:
                # Якщо шлях не знайдено - спробувати інших виробників
                for producer in graph.producers:
                    new_path, _ = find_cheapest_path(graph, producer.id, store_id,
                                                     open_warehouse_ids, store.demand)
                    if new_path:
                        chrom.routes[store.id] = {
                            'producer': producer.id,
                            'path': new_path
                        }
                        break

    # ===== 3. ВИПРАВЛЕННЯ ПЕРЕВАНТАЖЕНЬ ВИРОБНИКІВ =====
    producer_load, warehouse_load = calculate_resource_loads(chrom, graph)

    for producer in graph.producers:
        if producer_load.get(producer.id, 0) > producer.capacity:
            # Знайти магазини цього виробника
            stores_from_producer = [
                s for s in graph.stores
                if chrom.routes[s.id]['producer'] == producer.id
            ]

            # Сортувати за вартістю доставки (найдорожчі першими)
            stores_from_producer.sort(
                key=lambda s: calculate_route_cost(chrom, graph, s),
                reverse=True
            )

            # Перепризначити до інших виробників
            for store in stores_from_producer:
                current_load = producer_load.get(producer.id, 0)
                if current_load <= producer.capacity:
                    break

                # Знайти альтернативного виробника
                best_alternative = None
                best_cost = float('inf')

                for alt_producer in graph.producers:
                    if alt_producer.id == producer.id:
                        continue

                    alt_load = producer_load.get(alt_producer.id, 0)
                    if alt_load + store.demand > alt_producer.capacity:
                        continue

                    store_id = len(graph.producers) + len(graph.warehouses) + store.id
                    path, cost = find_cheapest_path(graph, alt_producer.id, store_id,
                                                    open_warehouse_ids, store.demand)

                    if path and cost < best_cost:
                        best_cost = cost
                        best_alternative = (alt_producer.id, path)

                if best_alternative:
                    alt_producer_id, path = best_alternative
                    chrom.routes[store.id] = {
                        'producer': alt_producer_id,
                        'path': path
                    }
                    producer_load[producer.id] -= store.demand
                    producer_load[alt_producer_id] = producer_load.get(alt_producer_id, 0) + store.demand

    # ===== 4. ВИПРАВЛЕННЯ ПЕРЕВАНТАЖЕНЬ СКЛАДІВ =====
    # Перерахувати після виправлення виробників
    producer_load, warehouse_load = calculate_resource_loads(chrom, graph)

    for warehouse in graph.warehouses:
        if warehouse_load.get(warehouse.id, 0) > warehouse.capacity:
            # Знайти маршрути через цей склад
            stores_through = []
            for store in graph.stores:
                path = chrom.routes[store.id]['path']
                warehouse_node = graph.get_node_id_from_warehouse(warehouse.id)
                if warehouse_node in path:
                    stores_through.append(store)

            # Перемаршрутизувати найдовші маршрути
            stores_through.sort(key=lambda s: len(chrom.routes[s.id]['path']), reverse=True)

            for store in stores_through:
                current_load = warehouse_load.get(warehouse.id, 0)
                if current_load <= warehouse.capacity:
                    break

                # Знайти альтернативний шлях БЕЗ цього складу
                producer_id = chrom.routes[store.id]['producer']
                store_id = len(graph.producers) + len(graph.warehouses) + store.id

                # Тимчасово "закрити" перевантажений склад
                temp_open = open_warehouse_ids.copy()
                if warehouse.id in temp_open:
                    temp_open.remove(warehouse.id)

                if temp_open:  # якщо залишились інші склади
                    new_path, _ = find_cheapest_path(graph, producer_id, store_id,
                                                     temp_open, store.demand)
                    if new_path:
                        # Отримати старі склади
                        old_warehouses = set()
                        for node in chrom.routes[store.id]['path']:
                            if graph.get_node_type(node) == 'warehouse':
                                old_warehouses.add(graph.get_warehouse_id_from_node(node))

                        # Отримати нові склади
                        new_warehouses = set()
                        for node in new_path:
                            if graph.get_node_type(node) == 'warehouse':
                                new_warehouses.add(graph.get_warehouse_id_from_node(node))

                        # Оновити маршрут
                        chrom.routes[store.id]['path'] = new_path

                        # Перерахувати навантаження
                        for w_id in old_warehouses:
                            warehouse_load[w_id] -= store.demand
                        for w_id in new_warehouses:
                            warehouse_load[w_id] = warehouse_load.get(w_id, 0) + store.demand

    return chrom


def calculate_route_cost(chrom: RouteChromosome, graph: LogisticsGraph, store: Store) -> float:
    """Обчислює вартість маршруту для конкретного магазину"""
    route_data = chrom.routes.get(store.id)
    if not route_data or not route_data['path']:
        return float('inf')

    path = route_data['path']
    cost = 0

    for i in range(len(path) - 1):
        edge = graph.get_edge(path[i], path[i + 1])
        if edge:
            cost += edge.get_cost(store.demand)

    return cost


# ====================================================================================
# ГЕНЕТИЧНІ ОПЕРАТОРИ
# ====================================================================================

def tournament_selection(population: List[RouteChromosome], k: int) -> RouteChromosome:
    """Турнірна селекція"""
    tournament = random.sample(population, k)
    return min(tournament, key=lambda x: x.fitness)


def crossover(parent1: RouteChromosome, parent2: RouteChromosome,
              graph: LogisticsGraph) -> Tuple[RouteChromosome, RouteChromosome]:
    """
    Схрещування двох батьківських хромосом.
    """
    child1 = RouteChromosome(graph)
    child2 = RouteChromosome(graph)

    # ===== 1. СХРЕЩУВАННЯ СКЛАДІВ =====
    n_warehouses = len(graph.warehouses)

    # Одноточкове схрещування
    crossover_point = random.randint(1, n_warehouses - 1)

    child1.open_warehouses = (parent1.open_warehouses[:crossover_point] +
                              parent2.open_warehouses[crossover_point:])
    child2.open_warehouses = (parent2.open_warehouses[:crossover_point] +
                              parent1.open_warehouses[crossover_point:])

    # ===== 2. СХРЕЩУВАННЯ МАРШРУТІВ =====
    # Кожна дитина успадковує маршрути від обох батьків

    for store in graph.stores:
        # 50% шанс успадкувати від кожного батька
        if random.random() < 0.5:
            child1.routes[store.id] = parent1.routes[store.id].copy()
            child2.routes[store.id] = parent2.routes[store.id].copy()
        else:
            child1.routes[store.id] = parent2.routes[store.id].copy()
            child2.routes[store.id] = parent1.routes[store.id].copy()

    return child1, child2


def mutate(chrom: RouteChromosome, mutation_rate: float, graph: LogisticsGraph) -> RouteChromosome:
    """
    Мутація хромосоми.
    """
    if random.random() > mutation_rate:
        return chrom

    mutation_type = random.choice(['warehouse', 'producer', 'route'])

    # ===== МУТАЦІЯ 1: Змінити відкриті склади =====
    if mutation_type == 'warehouse':
        n_warehouses = len(graph.warehouses)

        if random.random() < 0.5:
            # Закрити випадковий склад
            open_ids = chrom.get_open_warehouse_ids()
            if len(open_ids) > 2:  # залишити мінімум 2 відкритих
                to_close = random.choice(open_ids)
                chrom.open_warehouses[to_close] = 0
        else:
            # Відкрити випадковий склад
            closed_ids = [i for i, is_open in enumerate(chrom.open_warehouses) if is_open == 0]
            if closed_ids:
                to_open = random.choice(closed_ids)
                chrom.open_warehouses[to_open] = 1

    # ===== МУТАЦІЯ 2: Змінити виробника для магазину =====
    elif mutation_type == 'producer':
        store = random.choice(graph.stores)
        store_id = len(graph.producers) + len(graph.warehouses) + store.id

        # Вибрати іншого виробника
        current_producer = chrom.routes[store.id]['producer']
        other_producers = [p for p in graph.producers if p.id != current_producer]

        if other_producers:
            new_producer = random.choice(other_producers)
            open_warehouse_ids = chrom.get_open_warehouse_ids()

            path, _ = find_cheapest_path(graph, new_producer.id, store_id,
                                         open_warehouse_ids, store.demand)

            if path:
                chrom.routes[store.id] = {
                    'producer': new_producer.id,
                    'path': path
                }

    # ===== МУТАЦІЯ 3: Змінити маршрут =====
    elif mutation_type == 'route':
        store = random.choice(graph.stores)
        store_id = len(graph.producers) + len(graph.warehouses) + store.id
        producer_id = chrom.routes[store.id]['producer']

        open_warehouse_ids = chrom.get_open_warehouse_ids()

        # Використати випадковий шлях замість Дейкстри
        if random.random() < 0.3:
            path = find_random_path(graph, producer_id, store_id, open_warehouse_ids)
        else:
            path, _ = find_cheapest_path(graph, producer_id, store_id,
                                         open_warehouse_ids, store.demand)

        if path:
            chrom.routes[store.id]['path'] = path

    return chrom


# ====================================================================================
# 🔥 СПРОЩЕНИЙ ГЕНЕТИЧНИЙ АЛГОРИТМ (БЕЗ ЛОКАЛЬНОГО ПОШУКУ)
# ====================================================================================

def genetic_algorithm(graph: LogisticsGraph,
                      pop_size: int = 100,
                      n_generations: int = 300,
                      crossover_rate: float = 0.85,
                      mutation_rate: float = 0.05,
                      tournament_size: int = 4,
                      elitism: int = 3) -> RouteChromosome:
    """
    Генетичний алгоритм для оптимізації логістичної мережі.

    Видалено:
    - Локальний пошук (не критично для роботи)
    - Adaptive mutation rate (тепер фіксована)

    Додано:
    - Валідація кращого рішення кожні 50 поколінь
    - Більш детальний вивід про штрафи
    """

    # ===== ІНІЦІАЛІЗАЦІЯ =====
    population = []

    # Створити жадібні хромосоми
    hrm = 0
    for hrm in range(pop_size // 5):
        greedy = create_greedy_chromosome(graph)
        greedy = repair_chromosome(greedy, graph)
        greedy.fitness = calculate_fitness(greedy, graph)
        population.append(greedy)

    # Створити решту випадкових
    for hrm in range(pop_size):
        chrom = create_random_chromosome(graph)
        chrom = repair_chromosome(chrom, graph)
        chrom.fitness = calculate_fitness(chrom, graph)
        population.append(chrom)


    # Найкраще рішення
    best_ever = min(population, key=lambda x: x.fitness)
    print(f"\nПочаткове найкраще: {best_ever.fitness:,.0f} грн")

    # ===== ЕВОЛЮЦІЯ =====
    for generation in range(n_generations):
        # Елітизм: зберегти найкращих
        population.sort(key=lambda x: x.fitness)
        elite = population[:elitism]

        # Нова популяція
        new_population = elite.copy()

        # Створити нащадків
        while len(new_population) < pop_size:
            # Селекція
            parent1 = tournament_selection(population, tournament_size)
            parent2 = tournament_selection(population, tournament_size)

            # Схрещування
            if random.random() < crossover_rate:
                child1, child2 = crossover(parent1, parent2, graph)
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            # Мутація (фіксована ймовірність)
            child1 = mutate(child1, mutation_rate, graph)
            child2 = mutate(child2, mutation_rate, graph)

            # Ремонт
            child1 = repair_chromosome(child1, graph)
            child2 = repair_chromosome(child2, graph)

            # Fitness
            child1.fitness = calculate_fitness(child1, graph)
            child2.fitness = calculate_fitness(child2, graph)

            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

        # Оновити найкраще
        current_best = min(population, key=lambda x: x.fitness)
        if current_best.fitness < best_ever.fitness:
            best_ever = current_best.copy()

        # Вивід прогресу
        if (generation + 1) % 10 == 0:
            avg_fitness = sum(c.fitness for c in population) / len(population)

            # 🔥 ВАЛІДАЦІЯ НАЙКРАЩОГО РІШЕННЯ
            is_valid, errors = validate_solution(best_ever, graph)
            validity_status = "✅ ВАЛІДНИЙ" if is_valid else f"❌ НЕ ВАЛІДНИЙ ({len(errors)} помилок)"

            print(f"Покоління {generation + 1:3d}: "
                  f"Найкраще = {best_ever.fitness:>12,.0f} | "
                  f"Середнє = {avg_fitness:>12,.0f} | "
                  f"{validity_status}")

            # Якщо не валідний - показати перші 3 помилки
            if not is_valid and (generation + 1) % 100 == 0:
                print("  Помилки:")
                for error in errors[:3]:
                    print(f"    {error}")
                if len(errors) > 3:
                    print(f"    ... та ще {len(errors) - 3} помилок")


    is_valid, errors = validate_solution(best_ever, graph)

    if is_valid:
        print("Рішення ВАЛІДНЕ - всі обмеження дотримані!")
    else:
        print(f"Рішення НЕ ВАЛІДНЕ - знайдено {len(errors)} помилок:")
        for error in errors[:10]:
            print(f"  {error}")
        if len(errors) > 10:
            print(f"  ... та ще {len(errors) - 10} помилок")

    return best_ever


# ====================================================================================
# ВИВЕДЕННЯ РЕЗУЛЬТАТІВ
# ====================================================================================

def print_solution(solution: RouteChromosome, graph: LogisticsGraph):
    # Відкриті склади
    open_warehouse_ids = solution.get_open_warehouse_ids()
    print(f"\nВідкриті склади ({len(open_warehouse_ids)}):")
    opening_cost = 0
    for idx in open_warehouse_ids:
        warehouse = graph.warehouses[idx]
        print(f"  Склад {idx}: вартість = {warehouse.opening_cost:,} грн, "
              f"місткість = {warehouse.capacity} тонн")
        opening_cost += warehouse.opening_cost

    # Обчислити навантаження
    producer_load, warehouse_load = calculate_resource_loads(solution, graph)

    # Статистика по виробникам
    print(f"\nВикористання виробників:")
    for producer in graph.producers:
        load = producer_load.get(producer.id, 0)
        utilization = (load / producer.capacity * 100) if producer.capacity > 0 else 0
        status = "✅" if load <= producer.capacity else "❌ ПЕРЕВАНТАЖЕННЯ"
        print(f"  Виробник {producer.id}: завантаження = {load}/{producer.capacity} тонн "
              f"({utilization:.1f}%) {status}")

    # Статистика по складах
    print(f"\nЗавантаження складів:")
    for warehouse in graph.warehouses:
        if warehouse.id in open_warehouse_ids:
            load = warehouse_load.get(warehouse.id, 0)
            utilization = (load / warehouse.capacity * 100) if warehouse.capacity > 0 else 0
            status = "✅" if load <= warehouse.capacity else "❌ ПЕРЕВАНТАЖЕННЯ"
            print(f"  Склад {warehouse.id}: завантаження = {load}/{warehouse.capacity} тонн "
                  f"({utilization:.1f}%) {status}")

    # Вартість транспортування
    transport_cost = 0
    for store in graph.stores:
        cost = calculate_route_cost(solution, graph, store)
        transport_cost += cost


    # Виведення з штрафами
    print(f"  Вартість відкриття складів:  {opening_cost:>15,.0f} грн")
    print(f"  Вартість транспортування:    {transport_cost:>15,.0f} грн")

    # 🔥 ФІНАЛЬНА ВАЛІДАЦІЯ
    is_valid, errors = validate_solution(solution, graph)
    if is_valid:
        print("\nРішення ВАЛІДНЕ!")
    else:
        print(f"\nРішення НЕ ВАЛІДНЕ! Помилки:")
        for error in errors[:5]:
            print(f"  {error}")

def main():
    # Параметри задачі
    N_PRODUCERS = 6
    N_WAREHOUSES = 12
    N_STORES = 25

    graph = generate_logistics_graph(N_PRODUCERS, N_WAREHOUSES, N_STORES,
                                     connectivity=0.6, seed=1102)

    solution = genetic_algorithm(
        graph,
        pop_size=100,
        n_generations=300,
        mutation_rate=0.05,
        tournament_size=4,
        elitism=3
    )

    # Виводимо результат
    print_solution(solution, graph)

    # Запускаємо ILP для порівняння
    ilp_result = solve_ilp_graph(graph, time_limit=600)
    print_ilp_solution(ilp_result, graph)
    compare_ga_and_ilp(solution, graph, ilp_result, graph)


if __name__ == "__main__":
    random.seed(1102)
    main()