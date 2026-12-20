"""Curated technical concepts for the AbhiAI instruction-tuning dataset.

Each entry is ``(definition, example, why_it_matters)``.  The data is authored
for this project and kept deliberately short so answers fit the model's
256-token context window.
"""

from __future__ import annotations

from typing import Dict, Tuple

TECHNICAL_CONCEPTS: Dict[str, Tuple[str, str, str]] = {
    # ------------------------------------------------------------------
    # Data structures and algorithms
    # ------------------------------------------------------------------
    "an array": (
        "An array is an ordered collection of elements stored in contiguous memory and accessed by index. Reading or writing an element by index is O(1).",
        "For example, int[] scores = {90, 85, 77}; scores[1] returns 85.",
        "Arrays give fast random access and good cache locality, but inserting or deleting in the middle costs O(n) and many languages use a fixed size.",
    ),
    "a string": (
        "A string is a sequence of characters. In Java and Python, strings are immutable, so operations that appear to modify one actually create a new string.",
        "For example, concatenating many pieces in a loop creates many temporary strings unless a builder or join is used.",
        "Strings matter for text processing, parsing, and user input, and immutability makes them safe to share but potentially expensive to modify repeatedly.",
    ),
    "recursion": (
        "Recursion is a technique where a function calls itself on a smaller input until it reaches a base case.",
        "For example, factorial(n) returns 1 when n is 0, and otherwise returns n times factorial(n - 1).",
        "Recursion is natural for trees, graphs, and divide-and-conquer algorithms, but every call uses stack space and a missing base case causes infinite recursion.",
    ),
    "backtracking": (
        "Backtracking builds a solution one choice at a time and abandons a partial solution as soon as it violates a constraint.",
        "For example, the N-Queens solver places one queen per row and undoes a placement when it attacks another queen.",
        "It solves constraint problems such as permutations, subsets, and puzzles, but the worst case is exponential even though pruning often makes it practical.",
    ),
    "greedy algorithms": (
        "A greedy algorithm makes the locally best choice at each step and never reconsiders it.",
        "For example, activity selection repeatedly chooses the activity that finishes earliest.",
        "Greedy methods are simple and fast when a greedy-choice property can be proved, but they can produce wrong answers on problems that need global planning.",
    ),
    "divide and conquer": (
        "Divide and conquer splits a problem into smaller subproblems, solves them recursively, and combines their results.",
        "For example, merge sort divides the array in half, sorts each half, and merges the two sorted halves.",
        "The approach enables efficient algorithms such as merge sort and binary search, at the cost of recursion and extra work to combine results.",
    ),
    "insertion sort": (
        "Insertion sort builds a sorted prefix by inserting each new element into its correct position.",
        "For example, it works like sorting playing cards in your hand one card at a time.",
        "It is simple and fast for small or nearly sorted arrays, but its worst-case time is O(n^2).",
    ),
    "selection sort": (
        "Selection sort repeatedly finds the smallest remaining element and moves it to the next position.",
        "For example, after the first pass the smallest element is at index 0, after the second pass the next smallest is at index 1, and so on.",
        "It is easy to implement and performs at most O(n) swaps, but it is O(n^2) and does not adapt to already sorted input.",
    ),
    "bubble sort": (
        "Bubble sort repeatedly compares adjacent elements and swaps them when they are out of order.",
        "For example, one pass moves the largest remaining element to the end of the array.",
        "It is mainly useful for teaching because its average and worst-case time is O(n^2), although an early-exit version is O(n) on sorted input.",
    ),
    "heap sort": (
        "Heap sort builds a max heap and repeatedly swaps the root with the last element, then restores the heap.",
        "For example, after building a max heap, the largest element is extracted and placed at the end of the array each round.",
        "It guarantees O(n log n) time and sorts in place, but it is not stable and has poor cache locality compared with quicksort.",
    ),
    "counting sort": (
        "Counting sort counts how many times each key occurs, then uses prefix sums to place elements in order.",
        "For example, sorting exam scores in the range 0 to 100 only needs an array of 101 counters.",
        "It runs in O(n + k) time for integer keys in a small range, but it is not comparison-based and uses extra memory proportional to the key range.",
    ),
    "radix sort": (
        "Radix sort sorts numbers digit by digit, using a stable sort on each digit from least significant to most significant.",
        "For example, sorting 170, 45, and 75 processes the ones digit, then the tens digit, then the hundreds digit.",
        "It can sort fixed-width integers in linear time, but it needs extra memory and a stable subroutine.",
    ),
    "linear search": (
        "Linear search checks each element from the beginning until it finds the target or reaches the end.",
        "For example, searching for 7 in an unsorted list compares 7 with each element in turn.",
        "It works on unsorted data and is simple, but its time complexity is O(n).",
    ),
    "hash collisions": (
        "A hash collision happens when two different keys map to the same bucket in a hash table.",
        "For example, if two names hash to index 4, the table can store both in a linked list at that index or probe for another empty slot.",
        "Collisions are unavoidable, and handling them well is what keeps hash-table operations close to O(1).",
    ),
    "the load factor of a hash table": (
        "The load factor is the number of stored entries divided by the number of buckets.",
        "For example, 75 entries in 100 buckets give a load factor of 0.75, which is a common threshold for resizing.",
        "A high load factor increases collisions and slows lookups, so hash tables resize and rehash when it grows too large.",
    ),
    "a circular queue": (
        "A circular queue is a fixed-size queue where the rear index wraps around to the front when it reaches the end of the array.",
        "For example, after the last slot is used, the next insertion goes into slot 0 instead of shifting all elements.",
        "It avoids wasting space and shifting elements, which makes it useful for buffers and scheduling.",
    ),
    "a deque": (
        "A deque is a double-ended queue that supports insertion and removal at both the front and the back.",
        "For example, a sliding-window maximum can be computed with a deque that stores candidate indices.",
        "Deques are useful when both ends are active, such as undo history, work stealing, and sliding-window algorithms.",
    ),
    "a trie": (
        "A trie is a tree that stores strings character by character, so words with a shared prefix share the same path.",
        "For example, inserting cat, car, and cart reuses the c-a path and adds only the differing branches.",
        "Tries make prefix search and autocomplete fast, but they can use a lot of memory for large alphabets.",
    ),
    "a segment tree": (
        "A segment tree stores aggregate information for intervals of an array in a binary tree.",
        "For example, a range-sum segment tree can answer the sum of indices 3 through 9 in O(log n) time.",
        "It supports fast range queries and point updates, which is why it appears in competitive programming and analytics.",
    ),
    "a disjoint-set data structure": (
        "A disjoint-set structure, also called union-find, tracks which elements belong to the same group.",
        "For example, it can test whether two computers are already connected before adding a network cable.",
        "With path compression and union by rank, find and union are almost constant time and are used by Kruskal's algorithm.",
    ),
    "Kruskal's algorithm": (
        "Kruskal's algorithm builds a minimum spanning tree by sorting edges by weight and adding each edge that does not create a cycle.",
        "For example, it processes the cheapest edges first and uses union-find to reject edges whose endpoints are already connected.",
        "It is simple and works well for sparse graphs, with O(E log E) time dominated by sorting.",
    ),
    "Prim's algorithm": (
        "Prim's algorithm grows a minimum spanning tree from one starting vertex by repeatedly adding the cheapest edge that connects the tree to a new vertex.",
        "For example, it can connect a set of cities with the least total road length.",
        "It is efficient for dense graphs when implemented with an adjacency matrix or a priority queue.",
    ),
    "Bellman-Ford algorithm": (
        "Bellman-Ford finds shortest paths from one source by relaxing every edge up to V minus 1 times.",
        "For example, it can handle a graph with negative edge weights and detect a negative cycle if a further relaxation is still possible.",
        "It is slower than Dijkstra at O(VE) but supports negative weights and negative-cycle detection.",
    ),
    "Floyd-Warshall algorithm": (
        "Floyd-Warshall computes shortest paths between every pair of vertices by trying each vertex as an intermediate point.",
        "For example, it builds a distance matrix and improves dist[i][j] through dist[i][k] + dist[k][j].",
        "It is simple and handles negative edges, but O(V^3) time limits it to small graphs.",
    ),
    "the A* search algorithm": (
        "A* is a best-first search that ranks nodes by f = g + h, where g is the cost so far and h is an estimated cost to the goal.",
        "For example, a map-routing program uses straight-line distance as the heuristic for the remaining distance.",
        "A* finds optimal paths when the heuristic is admissible and can explore far fewer nodes than Dijkstra.",
    ),
    "the Knuth-Morris-Pratt algorithm": (
        "KMP preprocesses the pattern into a prefix table so that after a mismatch it does not recheck characters it already knows match.",
        "For example, when searching for ababaca, the prefix table tells the search how far to shift after a partial match.",
        "It performs string matching in O(n + m) time, which matters for long texts and repeated searches.",
    ),
    "the sliding window technique": (
        "The sliding window technique maintains a contiguous range of elements and moves its boundaries to avoid recomputing from scratch.",
        "For example, the longest substring without repeated characters can be found by expanding the right edge and moving the left edge when a duplicate appears.",
        "It turns many subarray and substring problems from O(n^2) into O(n).",
    ),
    "the two-pointer technique": (
        "The two-pointer technique uses two indices that move through a sequence, often toward each other or in the same direction.",
        "For example, finding a pair that sums to a target in a sorted array moves the left pointer up or the right pointer down after each comparison.",
        "It reduces many O(n^2) scans to O(n) when the data is sorted or has a monotonic property.",
    ),
    "a monotonic stack": (
        "A monotonic stack keeps its elements in increasing or decreasing order by popping elements that violate the order.",
        "For example, the next greater element for each array position can be found by keeping a decreasing stack of indices.",
        "It solves next-greater, previous-smaller, and histogram problems in O(n) time.",
    ),
    "an adjacency matrix": (
        "An adjacency matrix is a V by V grid where entry i,j stores whether an edge exists or what its weight is.",
        "For example, a matrix with 1 at row 2, column 5 means vertex 2 connects to vertex 5.",
        "It gives O(1) edge lookup and is easy to implement, but it uses O(V^2) memory and is wasteful for sparse graphs.",
    ),
    # ------------------------------------------------------------------
    # Databases
    # ------------------------------------------------------------------
    "a primary key": (
        "A primary key is a column or set of columns that uniquely identifies each row and cannot contain null values.",
        "For example, student_id can be the primary key of a students table.",
        "It enforces uniqueness, gives rows a stable identity, and is usually backed by an index.",
    ),
    "a foreign key": (
        "A foreign key is a column that references the primary key of another table.",
        "For example, orders.customer_id can reference customers.customer_id.",
        "It enforces referential integrity so an order cannot point to a customer that does not exist.",
    ),
    "a candidate key": (
        "A candidate key is a minimal set of columns that uniquely identifies a row; one candidate key is chosen as the primary key.",
        "For example, email and phone_number might each uniquely identify a user, so both are candidate keys.",
        "Understanding candidate keys is necessary for normalisation and for choosing a stable primary key.",
    ),
    "the difference between WHERE and HAVING in SQL": (
        "WHERE filters individual rows before grouping, while HAVING filters groups after GROUP BY and aggregation.",
        "For example, WHERE amount > 100 filters orders first, while HAVING COUNT(*) > 3 filters customers with more than three matching orders.",
        "Using HAVING for row-level filters is usually slower and conceptually wrong because aggregation has already happened.",
    ),
    "SQL GROUP BY": (
        "GROUP BY collects rows that share the same values in the listed columns so aggregate functions can be applied to each group.",
        "For example, SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id counts orders per customer.",
        "It is the basis for summarising data, but selected non-aggregated columns must belong to the grouping key.",
    ),
    "the difference between UNION and UNION ALL": (
        "UNION combines two result sets and removes duplicate rows, while UNION ALL keeps every row including duplicates.",
        "For example, combining two customer lists with UNION removes repeated customers, while UNION ALL preserves both copies.",
        "UNION ALL is faster because it skips duplicate removal, and the right choice depends on whether duplicates are meaningful.",
    ),
    "transactions in databases": (
        "A transaction is a unit of work that must either commit completely or roll back completely.",
        "For example, transferring money debits one account and credits another; a failure between the two steps must undo the debit.",
        "Transactions protect consistency under failures and concurrent access through the ACID properties.",
    ),
    "a database rollback": (
        "A rollback undoes the changes made by the current transaction and returns the database to its previous consistent state.",
        "For example, if a credit step fails after a debit, the transaction rolls back so the money is not lost.",
        "Rollback is how atomicity is enforced when part of a transaction cannot complete.",
    ),
    "a dirty read": (
        "A dirty read happens when one transaction reads data written by another transaction that has not committed yet.",
        "For example, transaction B sees an updated balance from transaction A, then A rolls back, so B used data that never officially existed.",
        "It is an isolation anomaly that stronger isolation levels prevent.",
    ),
    "a phantom read": (
        "A phantom read happens when a transaction repeats a query and sees new rows inserted or committed by another transaction.",
        "For example, a query for all students with grade A returns three rows, then returns four after another transaction inserts a matching student.",
        "It matters for serializability and is addressed by stronger isolation or locking strategies.",
    ),
    "database sharding": (
        "Sharding splits a large dataset across multiple databases, usually by a shard key such as user ID or region.",
        "For example, users in Europe can be stored in one shard and users in Asia in another.",
        "Sharding enables horizontal scaling, but it complicates cross-shard queries, transactions, and rebalancing.",
    ),
    "database replication": (
        "Replication copies data from a primary database to one or more replicas.",
        "For example, a primary handles writes while read replicas serve reporting queries.",
        "Replication improves availability and read throughput, but replicas can lag and introduce consistency trade-offs.",
    ),
    "the difference between OLTP and OLAP": (
        "OLTP systems handle many short read and write transactions, while OLAP systems run complex analytical queries over large historical datasets.",
        "For example, an online store checkout is OLTP, while a monthly sales dashboard is OLAP.",
        "The workloads need different schemas and indexes, which is why analytical systems often denormalise deliberately.",
    ),
    "a database view": (
        "A view is a saved query that behaves like a virtual table.",
        "For example, a view can join orders and customers and expose only the columns that a reporting team needs.",
        "Views simplify access, hide complex joins, and can restrict which data a user sees.",
    ),
    "a stored procedure": (
        "A stored procedure is SQL logic saved inside the database and invoked by name.",
        "For example, a procedure can validate an order and insert its rows in one call.",
        "Procedures reduce network round trips and centralise logic, but they are harder to version and test than application code.",
    ),
    "a database trigger": (
        "A trigger is a block of logic that runs automatically after or before an insert, update, or delete.",
        "For example, an audit trigger can write a row to a history table whenever a salary changes.",
        "Triggers enforce rules close to the data, but hidden side effects can make debugging difficult.",
    ),
    "an inner join": (
        "An inner join returns only rows that have matching values in both joined tables.",
        "For example, joining orders and customers on customer_id returns orders that belong to an existing customer.",
        "It is the most common join when you need only related rows from both sides.",
    ),
    "a left join": (
        "A left join returns every row from the left table and matching rows from the right table, using nulls when there is no match.",
        "For example, a left join from customers to orders includes customers who have never placed an order.",
        "It is useful when the left side is the complete list and the right side is optional.",
    ),
    "a self join": (
        "A self join joins a table to itself using two aliases.",
        "For example, an employees table can join employee.manager_id to another copy's employee_id to list each employee with their manager.",
        "It is used for hierarchical data and for comparing rows within the same table.",
    ),
    "database deadlocks": (
        "A database deadlock happens when transactions hold locks and each waits for a lock held by another, so none can proceed.",
        "For example, transaction A locks row 1 and waits for row 2 while transaction B locks row 2 and waits for row 1.",
        "Databases detect deadlocks and roll back a victim, and consistent lock ordering helps avoid them.",
    ),
    # ------------------------------------------------------------------
    # Operating systems
    # ------------------------------------------------------------------
    "a context switch": (
        "A context switch saves the state of the current process or thread and restores the state of another so it can run.",
        "For example, the scheduler switches from a running process to a waiting process by saving registers and updating page tables.",
        "Context switches enable multitasking, but they cost time and hurt performance if they happen too often.",
    ),
    "first-come first-served scheduling": (
        "First-come first-served scheduling runs processes in the order they arrive.",
        "For example, if a long CPU-bound job arrives first, every short job behind it waits.",
        "It is simple and fair in arrival order, but the convoy effect can produce poor average waiting time.",
    ),
    "shortest job first scheduling": (
        "Shortest job first scheduling runs the process with the smallest CPU burst next.",
        "For example, if jobs need 2, 8, and 3 units, the scheduler runs 2, then 3, then 8.",
        "It minimises average waiting time when burst times are known, but long jobs can starve.",
    ),
    "round-robin scheduling": (
        "Round-robin scheduling gives each ready process a fixed time slice and then moves it to the back of the queue.",
        "For example, with a 10 ms quantum, each process runs for at most 10 ms before the next process gets a turn.",
        "It provides fairness and good response time, but a very small quantum causes too many context switches.",
    ),
    "starvation in operating systems": (
        "Starvation is a situation where a process waits indefinitely because other higher-priority processes keep getting scheduled.",
        "For example, a low-priority batch job may never run if interactive jobs constantly arrive.",
        "Schedulers need fairness mechanisms so important work does not block other work forever.",
    ),
    "aging in scheduling": (
        "Aging gradually raises the priority of a process the longer it waits.",
        "For example, a low-priority job can gain priority each time it is passed over until it finally runs.",
        "It prevents starvation while still allowing priority scheduling to favour important work.",
    ),
    "a mutex": (
        "A mutex is a lock that allows only one thread at a time to enter a critical section.",
        "For example, two threads updating the same bank balance take turns while holding the mutex.",
        "It prevents race conditions, but holding a mutex too long reduces parallelism and can cause deadlocks.",
    ),
    "a semaphore": (
        "A semaphore is a counter that controls access to a shared resource, often using wait and signal operations.",
        "For example, a semaphore initialised to 3 allows at most three threads to use a pool of three database connections.",
        "Semaphores can limit concurrency or signal between threads, but incorrect ordering can deadlock.",
    ),
    "a monitor": (
        "A monitor combines shared data, methods, and condition variables so only one thread executes inside it at a time.",
        "For example, a bounded buffer can be implemented as a monitor with not-full and not-empty conditions.",
        "Monitors make synchronisation safer and easier to reason about than raw locks and semaphores.",
    ),
    "a critical section": (
        "A critical section is a region of code that accesses shared state and must not execute concurrently.",
        "For example, incrementing a shared counter needs a critical section because the read-modify-write is not atomic.",
        "Protecting critical sections prevents race conditions, but the protected region should be as short as possible.",
    ),
    "the producer-consumer problem": (
        "The producer-consumer problem coordinates threads that add items to a bounded buffer and threads that remove them.",
        "For example, a logging thread produces messages while a writer thread consumes them and writes them to disk.",
        "It demonstrates the need for mutual exclusion and for signalling when the buffer is full or empty.",
    ),
    "the banker's algorithm": (
        "The banker's algorithm avoids deadlock by granting a resource request only if the system remains in a safe state.",
        "For example, before lending more resources, it checks whether every process can still finish in some order.",
        "It guarantees deadlock avoidance, but it requires known maximum resource needs and is rarely used in general systems.",
    ),
    "FIFO page replacement": (
        "FIFO page replacement evicts the page that has been in memory the longest.",
        "For example, if pages 1, 2, and 3 are loaded in that order, the next miss evicts page 1.",
        "It is simple to implement, but it ignores usage and can suffer Belady's anomaly.",
    ),
    "LRU page replacement": (
        "LRU page replacement evicts the page that has not been used for the longest time.",
        "For example, if page 2 was used more recently than page 1, a miss evicts page 1 first.",
        "It uses locality well and often outperforms FIFO, but exact LRU needs extra bookkeeping.",
    ),
    "thrashing": (
        "Thrashing happens when a system spends most of its time paging data in and out instead of doing useful work.",
        "For example, too many processes compete for too little physical memory, so every process keeps faulting.",
        "It collapses CPU utilisation, and the fix is usually to reduce the degree of multiprogramming or improve the working set.",
    ),
    "the difference between internal and external fragmentation": (
        "Internal fragmentation is wasted space inside an allocated block, while external fragmentation is free memory split into gaps between allocated blocks.",
        "For example, a 20 KB allocation placed in a 32 KB block wastes 12 KB internally; many small free gaps that cannot satisfy a large request are external fragmentation.",
        "The distinction determines whether compaction, different block sizes, or paging is the right fix.",
    ),
    "the difference between paging and segmentation": (
        "Paging divides memory into fixed-size pages, while segmentation divides it into variable-size logical segments.",
        "For example, a program's code, stack, and heap can be separate segments, but each is still mapped through fixed-size pages.",
        "Paging avoids external fragmentation, while segmentation matches program structure but can fragment memory.",
    ),
    "demand paging": (
        "Demand paging loads a page into physical memory only when it is actually accessed.",
        "For example, a large program can start quickly because its unused pages remain on disk until needed.",
        "It enables virtual memory and fast startup, but too many page faults lead to thrashing.",
    ),
    "a translation lookaside buffer": (
        "A translation lookaside buffer is a small cache of recent virtual-to-physical page translations.",
        "For example, a TLB hit avoids reading the page table again for the same virtual page.",
        "It is critical for performance because every memory access needs address translation.",
    ),
    "an inode": (
        "An inode is a filesystem structure that stores a file's metadata and the locations of its data blocks.",
        "For example, a filename maps to an inode that records permissions, size, timestamps, and block pointers.",
        "Inodes separate names from file contents, which makes hard links and efficient metadata access possible.",
    ),
    # ------------------------------------------------------------------
    # Networking
    # ------------------------------------------------------------------
    "an IP address": (
        "An IP address is a numeric address that identifies a host on a network so packets can be routed to it.",
        "For example, 192.168.1.10 is a private IPv4 address commonly used inside a home network.",
        "IP addresses are the foundation of routing, but they are logical addresses that can change when a device moves.",
    ),
    "subnetting": (
        "Subnetting divides a larger network into smaller subnetworks using a subnet mask or prefix length.",
        "For example, a /24 prefix gives 256 addresses, while splitting it into /25 blocks creates two smaller subnets.",
        "It improves address management, limits broadcast domains, and supports network segmentation.",
    ),
    "DHCP": (
        "DHCP automatically assigns IP addresses, subnet masks, gateways, and DNS servers to devices.",
        "For example, a laptop joining Wi-Fi receives its network configuration from a DHCP server instead of needing manual setup.",
        "It reduces configuration errors and makes address reuse practical, but a failed DHCP server can block new devices.",
    ),
    "ARP": (
        "ARP maps a known IPv4 address to the MAC address of the device on the local network.",
        "For example, before sending a frame to 192.168.1.1, a host uses ARP to discover the router's MAC address.",
        "It is necessary for link-layer delivery on Ethernet, although ARP spoofing is a security risk.",
    ),
    "NAT": (
        "NAT translates private IP addresses into a public address as traffic leaves a network and translates replies back.",
        "For example, a home router lets many devices share one public IPv4 address.",
        "It conserves IPv4 addresses and hides internal hosts, but it complicates peer-to-peer connections.",
    ),
    "the difference between a router and a switch": (
        "A router connects different networks and forwards packets using IP addresses, while a switch connects devices within a local network using MAC addresses.",
        "For example, a switch connects office computers, and a router connects that office network to the internet.",
        "Routers make internetworking possible, while switches provide fast local forwarding.",
    ),
    "TCP flow control": (
        "TCP flow control prevents a fast sender from overwhelming a slow receiver by using a receive window.",
        "For example, the receiver advertises how many bytes it can accept, and the sender limits unacknowledged data to that amount.",
        "It protects receiver memory, while congestion control separately protects the network.",
    ),
    "TCP congestion control": (
        "TCP congestion control adjusts the sending rate based on network congestion signals such as packet loss and delay.",
        "For example, slow start increases the congestion window quickly, then congestion avoidance grows it cautiously.",
        "It keeps the network stable and shares bandwidth, but it can be unfair to flows with different round-trip times.",
    ),
    "HTTP methods": (
        "HTTP methods describe the action a request wants to perform, such as GET, POST, PUT, PATCH, and DELETE.",
        "For example, GET retrieves a resource, POST creates one, PUT replaces one, and DELETE removes one.",
        "Choosing the right method makes APIs predictable and supports safe and idempotent retries.",
    ),
    "HTTP status codes": (
        "HTTP status codes summarise whether a request succeeded or why it failed.",
        "For example, 200 means success, 301 is a redirect, 404 means not found, and 500 means a server error.",
        "They let clients handle responses correctly without parsing error text.",
    ),
    "the difference between cookies and sessions": (
        "A cookie is data stored in the browser, while a session is server-side state identified by a cookie or token.",
        "For example, a session cookie may contain only a random session ID, while the user's cart and login state stay on the server.",
        "Sessions keep sensitive data off the client, but they require server storage or a shared session store.",
    ),
    "WebSockets": (
        "WebSockets provide a persistent, full-duplex connection between a client and a server.",
        "For example, a chat application can push a new message immediately instead of polling every few seconds.",
        "They reduce latency and overhead for real-time features, but they need connection management and scaling support.",
    ),
    "a load balancer": (
        "A load balancer distributes incoming requests across multiple servers.",
        "For example, it can alternate requests between three backend servers and stop sending traffic to one that fails a health check.",
        "It improves availability and scalability, but it adds a component that must itself be reliable.",
    ),
    "a content delivery network": (
        "A content delivery network stores copies of static content on servers close to users.",
        "For example, a video or JavaScript file can be served from an edge location near the viewer instead of the origin server.",
        "It reduces latency and origin load, but cache invalidation and cost need planning.",
    ),
    "the difference between IPv4 and IPv6": (
        "IPv4 uses 32-bit addresses, while IPv6 uses 128-bit addresses and a larger address space.",
        "For example, IPv4 has about 4.3 billion addresses, while IPv6 can assign a huge number of addresses.",
        "IPv6 solves address exhaustion and simplifies some header processing, but adoption requires dual-stack support.",
    ),
    "a virtual private network": (
        "A VPN creates an encrypted tunnel that carries traffic between a client and a remote network.",
        "For example, an employee working from home can use a VPN to reach internal company services securely.",
        "It protects traffic on untrusted networks, but it is not a guarantee of anonymity.",
    ),
    "a firewall": (
        "A firewall filters network traffic according to rules about addresses, ports, and protocols.",
        "For example, it can allow inbound HTTPS on port 443 while blocking inbound database traffic.",
        "Firewalls are a basic security layer, but they do not stop attacks that arrive through allowed traffic.",
    ),
    "a proxy server": (
        "A proxy server is an intermediary that forwards requests between a client and another server.",
        "For example, a forward proxy can filter employee web access, while a reverse proxy can cache and route requests to backend services.",
        "Proxies support access control, caching, and hiding internal topology, but they add latency and another point of failure.",
    ),
    # ------------------------------------------------------------------
    # Object-oriented programming and languages
    # ------------------------------------------------------------------
    "the difference between a class and an object": (
        "A class is a blueprint that defines fields and methods, while an object is a concrete instance created from that class.",
        "For example, Student is a class, and a particular student named Asha is an object with her own values.",
        "Objects hold state at runtime, while classes define the shared structure and behaviour.",
    ),
    "abstraction in object-oriented programming": (
        "Abstraction exposes the essential behaviour of a component and hides its implementation details.",
        "For example, a Payment interface may expose pay(amount) without revealing whether the payment uses a card or a wallet.",
        "It reduces complexity and lets callers depend on a contract instead of implementation details.",
    ),
    "the difference between an interface and an abstract class": (
        "An interface defines a contract that classes can implement, while an abstract class can provide both shared implementation and abstract methods.",
        "For example, Java classes can implement multiple interfaces but can extend only one abstract class.",
        "Interfaces favour flexible contracts, while abstract classes favour reuse of common code.",
    ),
    "the difference between method overloading and overriding": (
        "Overloading uses the same method name with different parameter lists and is resolved at compile time, while overriding replaces a superclass method in a subclass and is resolved at runtime.",
        "For example, print(int) and print(String) overload print, while a subclass's draw() overrides a superclass's draw().",
        "Overriding enables runtime polymorphism, while overloading is mainly a convenience for similar operations.",
    ),
    "a constructor": (
        "A constructor initialises a new object and is called when the object is created.",
        "For example, new BankAccount(100) can set the opening balance and validate that it is not negative.",
        "Constructors enforce valid initial state and reduce the chance of objects being used before setup.",
    ),
    "the static keyword in Java": (
        "The static keyword makes a field or method belong to the class rather than to individual objects.",
        "For example, a static counter can track how many instances of a class have been created.",
        "Static members are shared and easy to call, but mutable static state complicates testing and concurrency.",
    ),
    "the final keyword in Java": (
        "The final keyword prevents reassignment of a variable, overriding of a method, or extension of a class, depending on where it is used.",
        "For example, a final field can be set once in the constructor and then never changed.",
        "It documents intent and supports safe immutability, but it is not a complete substitute for careful design.",
    ),
    "exception handling": (
        "Exception handling separates normal logic from error recovery using try, catch, and finally blocks.",
        "For example, reading a file can catch IOException, report a useful message, and close resources in finally.",
        "It makes failures explicit and recoverable, but catching every exception indiscriminately can hide bugs.",
    ),
    "the difference between checked and unchecked exceptions": (
        "Checked exceptions must be caught or declared by the compiler, while unchecked exceptions are runtime errors that do not require handling.",
        "For example, IOException is checked, while NullPointerException is unchecked.",
        "Checked exceptions document recoverable conditions, while unchecked exceptions usually indicate programming mistakes.",
    ),
    "the difference between a Python list and a tuple": (
        "A Python list is mutable and can change after creation, while a tuple is immutable.",
        "For example, a list can append new scores, but a tuple of coordinates cannot be modified in place.",
        "Tuples are safer for fixed records and can be used as dictionary keys when their contents are hashable.",
    ),
    "a Python dictionary": (
        "A Python dictionary maps keys to values using a hash table.",
        "For example, ages = {'Asha': 21, 'Ravi': 22} lets you look up a student's age by name.",
        "Dictionaries provide fast average-case lookup and are the standard structure for key-value data.",
    ),
    "a Python decorator": (
        "A Python decorator is a function that wraps another function or class to add behaviour without changing its body.",
        "For example, a timing decorator can measure how long a function takes and print the duration.",
        "Decorators reduce duplication for logging, caching, authentication, and other cross-cutting concerns.",
    ),
    "a Python generator": (
        "A Python generator produces values lazily using yield instead of building the whole result in memory.",
        "For example, a generator can read a large file one line at a time.",
        "Generators reduce memory use and make pipelines of transformations easy to compose.",
    ),
    "list comprehension in Python": (
        "A list comprehension builds a new list from an iterable in a single expression.",
        "For example, [x * x for x in range(5)] produces [0, 1, 4, 9, 16].",
        "It is concise and readable for simple transformations, but complex comprehensions should be replaced by loops.",
    ),
    "a Python virtual environment": (
        "A Python virtual environment is an isolated directory containing its own interpreter links and installed packages.",
        "For example, a project can install Django 4 in its environment without affecting another project that needs Django 3.",
        "It prevents dependency conflicts and makes project setup reproducible.",
    ),
    "the global interpreter lock": (
        "The global interpreter lock is a CPython mechanism that allows only one thread to execute Python bytecode at a time.",
        "For example, CPU-bound Python threads do not run in parallel on multiple cores, although I/O-bound threads can still overlap waits.",
        "It simplifies CPython's memory management but limits thread-based parallelism for CPU-heavy work.",
    ),
    "the difference between mutable and immutable objects": (
        "A mutable object can be changed after creation, while an immutable object cannot.",
        "For example, a list can be appended to, but a string or tuple cannot be modified in place.",
        "Mutability affects aliasing, hashability, and thread safety, so immutable objects are often safer to share.",
    ),
    "the difference between pass by value and pass by reference": (
        "Pass by value copies the argument, while pass by reference lets the function modify the caller's variable; Java and Python pass object references by value.",
        "For example, a Java method can mutate an object passed to it, but reassigning the parameter does not change the caller's reference.",
        "Understanding this prevents surprises when functions modify collections or objects.",
    ),
    "variable scope": (
        "Variable scope is the region of a program where a name is visible and usable.",
        "For example, a local variable declared inside a function is not accessible outside it, while a global variable is visible throughout the module.",
        "Clear scope prevents naming collisions and helps control object lifetime.",
    ),
    "the difference between == and equals() in Java": (
        "The == operator compares primitive values or object references, while equals() compares logical equality when a class overrides it.",
        "For example, two different String objects with the same text are equal by equals() but may not be equal by ==.",
        "Mixing them up is a common bug when comparing objects.",
    ),
    # ------------------------------------------------------------------
    # Software engineering and security
    # ------------------------------------------------------------------
    "agile development": (
        "Agile development is an iterative approach that delivers working software in small increments and adapts to feedback.",
        "For example, a team might plan two-week iterations, review a demo with users, and reprioritise the next iteration.",
        "It handles changing requirements well, but it still needs discipline, clear goals, and technical quality.",
    ),
    "scrum": (
        "Scrum is an agile framework built around short sprints, defined roles, and regular ceremonies.",
        "For example, a team holds sprint planning, a daily stand-up, a sprint review, and a retrospective.",
        "It creates a predictable cadence and visible progress, but it is not a complete engineering process by itself.",
    ),
    "the waterfall model": (
        "The waterfall model completes requirements, design, implementation, testing, and deployment in sequential phases.",
        "For example, a team finalises a requirements document before starting design.",
        "It is easy to explain and works for stable requirements, but late feedback makes changes expensive.",
    ),
    "continuous integration and continuous delivery": (
        "Continuous integration automatically builds and tests every change, while continuous delivery keeps the software ready to release.",
        "For example, a push can trigger tests, a build, and a deploy to a staging environment.",
        "The practice catches integration problems early and makes releases smaller and safer.",
    ),
    "test-driven development": (
        "Test-driven development writes a failing test first, then the smallest implementation that passes, then refactors.",
        "For example, before adding a discount rule, you write a test for the expected total and watch it fail.",
        "It improves design and regression safety, but it requires discipline and does not replace exploratory testing.",
    ),
    "code review": (
        "Code review is a structured inspection of a change by other developers before it is merged.",
        "For example, a reviewer checks correctness, readability, tests, and edge cases and leaves actionable comments.",
        "It catches defects and spreads knowledge, but reviews should focus on important issues rather than style preferences.",
    ),
    "refactoring": (
        "Refactoring improves the internal structure of code without changing its external behaviour.",
        "For example, extracting a long method into smaller named methods can make it easier to test and understand.",
        "It reduces future maintenance cost, but it should be backed by tests so behaviour is preserved.",
    ),
    "the singleton design pattern": (
        "The singleton pattern ensures a class has only one instance and provides a global access point to it.",
        "For example, a configuration manager might be implemented as a singleton.",
        "It is useful for truly shared resources, but it can hide dependencies and make testing harder.",
    ),
    "the factory design pattern": (
        "The factory pattern creates objects through a dedicated method or class instead of calling constructors directly.",
        "For example, a ShapeFactory can return a Circle or Square based on a string argument.",
        "It decouples callers from concrete classes and centralises creation logic.",
    ),
    "the model-view-controller pattern": (
        "MVC separates application data, user interface, and input handling into model, view, and controller components.",
        "For example, a web app's model handles database records, the view renders HTML, and the controller processes requests.",
        "The separation makes large applications easier to test and change.",
    ),
    "microservices": (
        "Microservices structure an application as small, independently deployable services that communicate over a network.",
        "For example, an online store might have separate services for users, orders, and payments.",
        "They enable independent scaling and team autonomy, but add distributed-system complexity.",
    ),
    "a monolithic architecture": (
        "A monolithic architecture packages an application as a single deployable unit.",
        "For example, a small web application might contain its UI, business logic, and database access in one codebase.",
        "It is simple to develop and deploy early on, but scaling and independent changes become harder as it grows.",
    ),
    "the difference between authentication and authorization": (
        "Authentication verifies who a user is, while authorization decides what that user is allowed to do.",
        "For example, logging in with a password authenticates a user, and checking an admin role authorizes access to an admin page.",
        "Confusing the two leads to security holes such as letting any logged-in user access protected resources.",
    ),
    "JSON Web Tokens": (
        "A JSON Web Token is a signed token that carries claims about a user or session.",
        "For example, an API can issue a JWT after login and verify its signature on later requests.",
        "JWTs enable stateless authentication, but revocation and secure storage need careful design.",
    ),
    "OAuth": (
        "OAuth is an authorization framework that lets an application access resources on behalf of a user without receiving the user's password.",
        "For example, a calendar app can request permission to read a user's events through an OAuth provider.",
        "It delegates access safely, but implementations must validate redirect URIs and scopes.",
    ),
    "SQL injection": (
        "SQL injection happens when untrusted input is concatenated into a SQL query and changes its meaning.",
        "For example, entering ' OR 1=1 -- into a login field can bypass a poorly built password check.",
        "Parameterised queries and input validation prevent it, making it one of the most important web security issues.",
    ),
    "cross-site scripting": (
        "Cross-site scripting injects malicious script into a page that other users view.",
        "For example, a comment field that renders raw HTML can execute a script that steals session cookies.",
        "Output encoding, input validation, and a content security policy reduce the risk.",
    ),
    "dependency injection": (
        "Dependency injection supplies an object's dependencies from outside instead of letting the object create them itself.",
        "For example, a service can receive a database connection through its constructor rather than constructing one internally.",
        "It makes code easier to test and swap implementations, but overuse can make the wiring hard to follow.",
    ),
    # ------------------------------------------------------------------
    # Machine learning
    # ------------------------------------------------------------------
    "the difference between supervised and unsupervised learning": (
        "Supervised learning trains on labelled examples, while unsupervised learning finds structure in data without labels.",
        "For example, predicting whether an email is spam uses labelled examples, while grouping customers by behaviour uses unlabeled data.",
        "The problem and available labels determine which approach and evaluation method make sense.",
    ),
    "the difference between classification and regression": (
        "Classification predicts a discrete class, while regression predicts a continuous value.",
        "For example, classifying an email as spam or not is classification, while predicting a house price is regression.",
        "The target type determines the loss function, metrics, and output layer.",
    ),
    "training, validation, and test sets": (
        "The training set fits model parameters, the validation set tunes choices, and the test set gives a final unbiased estimate.",
        "For example, a model can be trained on 70% of the data, tuned on 15%, and evaluated once on the remaining 15%.",
        "Keeping the test set untouched prevents accidentally reporting an optimistic score.",
    ),
    "the bias-variance tradeoff": (
        "Bias is error from overly simple assumptions, while variance is error from sensitivity to training data.",
        "For example, a linear model underfits a curved pattern, while a very deep tree can memorise noise and vary wildly across samples.",
        "Good models balance the two so they generalise to unseen data.",
    ),
    "the difference between precision and recall": (
        "Precision measures how many predicted positives are correct, while recall measures how many actual positives were found.",
        "For example, a spam filter that flags only obvious spam has high precision but may miss subtle spam and have low recall.",
        "The right tradeoff depends on whether false positives or false negatives are more costly.",
    ),
    "the F1 score": (
        "The F1 score is the harmonic mean of precision and recall.",
        "For example, precision 0.8 and recall 0.4 give an F1 score of about 0.53.",
        "It summarises both metrics in one number, which is useful for imbalanced classification.",
    ),
    "a confusion matrix": (
        "A confusion matrix counts true positives, false positives, false negatives, and true negatives.",
        "For example, a 2 by 2 matrix shows how often a classifier correctly labels spam and non-spam messages.",
        "It reveals which kind of error a model makes, unlike a single accuracy number.",
    ),
    "regularization in machine learning": (
        "Regularization penalises model complexity to reduce overfitting.",
        "For example, L2 regularization shrinks large weights, and dropout randomly disables neurons during training.",
        "It improves generalization, but too much regularization causes underfitting.",
    ),
    "an embedding": (
        "An embedding is a dense learned vector that represents an item such as a word, image, or user.",
        "For example, word embeddings place similar words near each other in vector space.",
        "Embeddings turn discrete or high-dimensional data into useful numeric features for models.",
    ),
    "a convolutional neural network": (
        "A convolutional neural network uses learned filters that slide over an input to detect local patterns.",
        "For example, early layers of an image CNN detect edges, while later layers detect shapes and objects.",
        "Weight sharing makes CNNs efficient for images and other grid-structured data.",
    ),
    "a recurrent neural network": (
        "A recurrent neural network processes a sequence step by step while carrying a hidden state.",
        "For example, an RNN can read a sentence word by word and maintain context for the next prediction.",
        "It handles variable-length sequences, but plain RNNs struggle with long-range dependencies.",
    ),
    "a large language model": (
        "A large language model is a Transformer trained to predict tokens from enormous amounts of text.",
        "For example, a chatbot generates a reply one token at a time based on the conversation so far.",
        "These models can write and reason broadly, but they are expensive and can produce confident errors.",
    ),
    "fine-tuning": (
        "Fine-tuning continues training a pretrained model on a smaller task-specific dataset.",
        "For example, a general language model can be fine-tuned on support tickets to answer customer questions in a consistent style.",
        "It adapts a model with less data than pretraining, but poor data or too much training can cause forgetting.",
    ),
    "retrieval-augmented generation": (
        "Retrieval-augmented generation retrieves relevant documents and includes them in the prompt before generating an answer.",
        "For example, a study assistant can search local notes and quote the matching section instead of relying only on model weights.",
        "It improves factual grounding and allows knowledge updates without retraining, but retrieval quality becomes critical.",
    ),
    # ------------------------------------------------------------------
    # Mathematics
    # ------------------------------------------------------------------
    "the difference between time and space complexity": (
        "Time complexity describes how running time grows with input size, while space complexity describes how memory use grows.",
        "For example, merge sort takes O(n log n) time and O(n) extra space, while heap sort takes O(n log n) time and O(1) extra space.",
        "The tradeoff matters when memory is limited or when an algorithm must run on very large inputs.",
    ),
    "a logarithm": (
        "A logarithm answers what exponent a base must be raised to in order to produce a value.",
        "For example, log base 2 of 8 is 3 because 2 cubed is 8.",
        "Logarithms explain why binary search and balanced trees grow slowly with input size.",
    ),
    "a base case in recursion": (
        "A base case is the condition that stops a recursive function from calling itself again.",
        "For example, factorial(0) returns 1, which ends the chain of factorial calls.",
        "Without a base case, recursion continues until the call stack overflows.",
    ),
    "a set": (
        "A set is a collection of unique elements with no defined order.",
        "For example, {1, 2, 3} has three elements, and adding another 2 does not change it.",
        "Sets provide fast membership tests and are useful for deduplication and graph visited tracking.",
    ),
    "matrix multiplication": (
        "Matrix multiplication combines the rows of one matrix with the columns of another using dot products.",
        "For example, multiplying an m by n matrix by an n by p matrix produces an m by p matrix.",
        "It is fundamental to graphics, optimisation, and neural networks, where naive multiplication costs O(n^3).",
    ),
    "modular arithmetic": (
        "Modular arithmetic works with remainders after division by a fixed modulus.",
        "For example, 17 mod 5 is 2, and clock arithmetic wraps around after 12.",
        "It is used in hashing, cyclic indices, cryptography, and competitive programming.",
    ),
    "the XOR operation": (
        "XOR returns 1 when two bits differ and 0 when they are the same.",
        "For example, 5 XOR 3 is 6 in binary because 101 XOR 011 equals 110.",
        "XOR is used for toggling bits, checksums, swapping values, and finding a unique element in a list.",
    ),
    "a prime number": (
        "A prime number is an integer greater than 1 whose only positive divisors are 1 and itself.",
        "For example, 7 is prime, while 9 is not because it equals 3 times 3.",
        "Primes are central to number theory and public-key cryptography.",
    ),
    "probability": (
        "Probability is a number between 0 and 1 that measures how likely an event is.",
        "For example, the probability of rolling a 3 on a fair six-sided die is 1/6.",
        "It underpins statistics, randomised algorithms, and machine learning.",
    ),
    "a graph": (
        "A graph is a collection of vertices connected by edges, optionally with weights or directions.",
        "For example, cities can be vertices and roads can be weighted edges representing distance.",
        "Graphs model networks, dependencies, maps, and social relationships.",
    ),
}
