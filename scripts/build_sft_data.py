"""Build an original instruction-tuning dataset for AbhiAI.

The examples below are written for this project.  They are intentionally
small and focused on the subjects AbhiAI is meant to help with.  For a real
assistant, replace or augment this with a larger, licensed, human-reviewed
instruction dataset.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.paths import default_processed_dir

CONCEPTS: Dict[str, Dict[str, str]] = {
    "polymorphism in Java": {
        "definition": (
            "Polymorphism lets one interface or method name represent multiple "
            "implementations. In Java, runtime polymorphism happens when a "
            "superclass reference points to a subclass object and an overridden "
            "method is dispatched based on the object's actual type."
        ),
        "example": (
            "For example, Shape s = new Circle(); s.area(); calls Circle's "
            "area method even though the reference type is Shape. Method "
            "overloading is compile-time polymorphism because the compiler "
            "chooses the method from the parameter types."
        ),
        "why": (
            "It matters because you can write code against a general contract "
            "and add new implementations without changing the calling code."
        ),
    },
    "inheritance in object-oriented programming": {
        "definition": (
            "Inheritance lets a subclass reuse and specialise the fields and "
            "methods of a superclass. It models an is-a relationship, such as "
            "a Car is a Vehicle."
        ),
        "example": (
            "class Vehicle { void move() { ... } } class Car extends Vehicle "
            "{ void move() { ... } } lets a Car override move while sharing "
            "common state."
        ),
        "why": (
            "It reduces duplication, but composition is often more flexible "
            "when the relationship is really has-a rather than is-a."
        ),
    },
    "encapsulation": {
        "definition": (
            "Encapsulation hides a class's internal state behind a controlled "
            "interface. Fields are usually private, and public methods enforce "
            "the class's invariants."
        ),
        "example": (
            "A BankAccount can keep balance private and expose deposit and "
            "withdraw methods that reject invalid amounts. Callers cannot put "
            "the account into an inconsistent state directly."
        ),
        "why": (
            "It limits the impact of change and makes code easier to reason "
            "about and test."
        ),
    },
    "a stack": {
        "definition": (
            "A stack is a last-in, first-out data structure. Push adds an item "
            "to the top, pop removes the top item, and peek reads it without "
            "removing it."
        ),
        "example": (
            "Function calls use a call stack. Undo systems also use a stack: "
            "the most recent action is undone first. All core operations are "
            "O(1)."
        ),
        "why": (
            "Stacks are essential for recursion, expression evaluation, and "
            "depth-first search."
        ),
    },
    "a queue": {
        "definition": (
            "A queue is a first-in, first-out data structure. Enqueue adds to "
            "the rear and dequeue removes from the front."
        ),
        "example": (
            "A printer queue processes jobs in arrival order. Breadth-first "
            "search uses a queue to explore vertices level by level."
        ),
        "why": (
            "Queues model fair scheduling and are the natural structure for "
            "BFS and producer-consumer pipelines."
        ),
    },
    "a linked list": {
        "definition": (
            "A linked list stores elements in nodes connected by pointers. "
            "Each node holds a value and a reference to the next node."
        ),
        "example": (
            "Inserting after a known node is O(1), but finding a node is O(n). "
            "A doubly linked list also stores a previous pointer, allowing "
            "backward traversal."
        ),
        "why": (
            "Linked lists avoid shifting elements, but arrays often win in "
            "practice because of cache locality."
        ),
    },
    "a hash table": {
        "definition": (
            "A hash table maps keys to values using a hash function. The hash "
            "selects a bucket, and collisions are handled by chaining or open "
            "addressing."
        ),
        "example": (
            "Python's dict and Java's HashMap are hash tables. Average lookup, "
            "insertion, and deletion are O(1), but a poor hash function or high "
            "load factor can degrade performance."
        ),
        "why": (
            "Hash tables are the default choice for fast key-value lookup and "
            "deduplication."
        ),
    },
    "a binary search tree": {
        "definition": (
            "A binary search tree keeps smaller keys in the left subtree and "
            "larger keys in the right subtree. Search, insert, and delete take "
            "O(log n) time when the tree is balanced."
        ),
        "example": (
            "Searching for 7 compares against the root, then moves left or "
            "right until it finds 7 or reaches a null child."
        ),
        "why": (
            "BSTs support ordered operations such as range queries and "
            "successor search. Unbalanced trees degrade to O(n), so balanced "
            "variants are used in practice."
        ),
    },
    "breadth-first search": {
        "definition": (
            "Breadth-first search explores a graph level by level using a "
            "queue. It visits all vertices at distance d before any vertex at "
            "distance d+1."
        ),
        "example": (
            "Starting from a source vertex, BFS marks it visited, enqueues its "
            "neighbours, and repeats. In an unweighted graph it finds shortest "
            "paths by edge count."
        ),
        "why": (
            "BFS is used for shortest paths, social-network distance, and "
            "flood-fill algorithms."
        ),
    },
    "depth-first search": {
        "definition": (
            "Depth-first search explores as far as possible along each branch "
            "before backtracking. It uses recursion or an explicit stack."
        ),
        "example": (
            "DFS can detect cycles, find connected components, and produce a "
            "topological ordering of a directed acyclic graph."
        ),
        "why": (
            "It is a simple foundation for many graph algorithms and uses less "
            "memory than BFS on wide graphs."
        ),
    },
    "merge sort": {
        "definition": (
            "Merge sort is a divide-and-conquer sorting algorithm. It splits "
            "the array in half, recursively sorts each half, and merges the two "
            "sorted halves."
        ),
        "example": (
            "Merging two sorted lists repeatedly takes the smaller front "
            "element. The recurrence T(n) = 2T(n/2) + O(n) gives O(n log n) "
            "time and O(n) extra space."
        ),
        "why": (
            "It has a guaranteed O(n log n) bound and is stable, which is why "
            "it is used for sorting linked lists and as a building block in "
            "hybrid sorts."
        ),
    },
    "quicksort": {
        "definition": (
            "Quicksort chooses a pivot, partitions the array into smaller and "
            "larger elements, and recursively sorts the partitions."
        ),
        "example": (
            "A good pivot splits the array roughly in half, giving O(n log n). "
            "A bad pivot such as the smallest element on every call gives "
            "O(n^2)."
        ),
        "why": (
            "It is fast in practice and sorts in place, but the worst case and "
            "pivot choice matter."
        ),
    },
    "dynamic programming": {
        "definition": (
            "Dynamic programming solves problems with overlapping subproblems "
            "by storing subproblem results. It needs optimal substructure."
        ),
        "example": (
            "For Fibonacci numbers, memoisation stores F(n-1) and F(n-2) so "
            "each value is computed once. Tabulation fills an array from the "
            "base cases upward."
        ),
        "why": (
            "DP turns exponential recursive solutions into polynomial ones for "
            "problems such as knapsack, edit distance, and longest common "
            "subsequence."
        ),
    },
    "Big O notation": {
        "definition": (
            "Big O notation describes an upper bound on how an algorithm's "
            "cost grows as input size grows. It keeps the dominant term and "
            "ignores constants."
        ),
        "example": (
            "An algorithm that scans an n-element array once is O(n). A nested "
            "loop over all pairs is O(n^2). Binary search is O(log n)."
        ),
        "why": (
            "It lets you compare algorithms independently of hardware and "
            "predict which one scales better."
        ),
    },
    "database normalisation": {
        "definition": (
            "Normalisation organises relational tables to reduce redundancy "
            "and update anomalies. Each normal form adds constraints on "
            "functional dependencies."
        ),
        "example": (
            "1NF requires atomic values. 2NF removes partial dependencies on a "
            "composite key. 3NF removes transitive dependencies. BCNF is a "
            "stronger form."
        ),
        "why": (
            "It keeps data consistent, but analytical systems sometimes "
            "denormalise deliberately for query speed."
        ),
    },
    "ACID properties": {
        "definition": (
            "ACID describes transaction guarantees: atomicity (all or "
            "nothing), consistency (valid state transitions), isolation "
            "(concurrent transactions do not interfere incorrectly), and "
            "durability (committed data survives failures)."
        ),
        "example": (
            "A bank transfer must debit one account and credit another "
            "atomically. If the system crashes halfway, the transaction rolls "
            "back."
        ),
        "why": (
            "ACID makes database behaviour predictable when failures and "
            "concurrency are present."
        ),
    },
    "SQL joins": {
        "definition": (
            "A join combines rows from two tables using a related column. An "
            "inner join keeps only matching rows. A left join keeps all rows "
            "from the left table and fills unmatched right columns with NULL."
        ),
        "example": (
            "SELECT s.name, c.title FROM students s JOIN enrollments e ON "
            "s.id = e.student_id JOIN courses c ON c.id = e.course_id; returns "
            "each student's enrolled courses."
        ),
        "why": (
            "Joins let normalized data be combined at query time without "
            "duplicating information in storage."
        ),
    },
    "a database index": {
        "definition": (
            "An index is an auxiliary data structure that speeds up lookups. "
            "A B-tree index supports equality and range queries in O(log n)."
        ),
        "example": (
            "An index on students.email makes WHERE email = ? fast. The cost "
            "is extra storage and slower inserts and updates."
        ),
        "why": (
            "Indexes are essential for read-heavy workloads, but unnecessary "
            "indexes waste space and slow writes."
        ),
    },
    "processes and threads": {
        "definition": (
            "A process is a running program with its own address space. A "
            "thread is an execution unit inside a process. Threads share "
            "memory, while processes are isolated."
        ),
        "example": (
            "A web server may use one process per worker and many threads per "
            "process. Shared memory makes communication fast but requires "
            "locks or other synchronisation."
        ),
        "why": (
            "The distinction determines isolation, communication cost, and the "
            "kinds of concurrency bugs you must handle."
        ),
    },
    "virtual memory": {
        "definition": (
            "Virtual memory gives each process the illusion of a large, "
            "contiguous address space. The operating system maps virtual pages "
            "to physical frames using page tables."
        ),
        "example": (
            "When a program accesses a page not in RAM, a page fault occurs "
            "and the OS loads it from disk. The TLB caches recent translations."
        ),
        "why": (
            "It provides isolation, simplifies memory allocation, and lets "
            "programs exceed physical RAM."
        ),
    },
    "deadlock": {
        "definition": (
            "A deadlock is a situation where processes wait forever because "
            "each holds a resource another needs. It requires mutual "
            "exclusion, hold and wait, no preemption, and circular wait."
        ),
        "example": (
            "Thread A locks X and waits for Y while thread B locks Y and waits "
            "for X. Neither can proceed."
        ),
        "why": (
            "Deadlocks freeze systems. They can be prevented by ordering locks, "
            "avoided by careful allocation, or detected and recovered from."
        ),
    },
    "the OSI model": {
        "definition": (
            "The OSI model describes networking in seven layers: physical, "
            "data link, network, transport, session, presentation, and "
            "application. Each layer provides services to the layer above it."
        ),
        "example": (
            "Ethernet is a data-link technology, IP is a network-layer "
            "protocol, TCP is a transport-layer protocol, and HTTP is an "
            "application-layer protocol."
        ),
        "why": (
            "Layering separates concerns and lets protocols evolve "
            "independently, although the practical TCP/IP model is more common."
        ),
    },
    "TCP versus UDP": {
        "definition": (
            "TCP is connection-oriented and reliable: it orders bytes, "
            "acknowledges data, retransmits losses, and controls congestion. "
            "UDP is connectionless and unreliable but has low overhead."
        ),
        "example": (
            "Web pages and file transfers use TCP. Live video, voice, and DNS "
            "queries often use UDP because occasional loss is acceptable and "
            "latency matters more."
        ),
        "why": (
            "The choice trades reliability and ordering against latency and "
            "overhead."
        ),
    },
    "HTTP and HTTPS": {
        "definition": (
            "HTTP is a request-response application protocol. A client sends a "
            "method, path, headers, and optional body; the server returns a "
            "status code, headers, and body. HTTPS runs HTTP over TLS."
        ),
        "example": (
            "GET /api/students HTTP/1.1 asks for a resource. A 200 response "
            "means success; 404 means not found. HTTPS encrypts the exchange "
            "and authenticates the server."
        ),
        "why": (
            "HTTP is the foundation of web APIs, and HTTPS protects "
            "credentials and data in transit."
        ),
    },
    "DNS": {
        "definition": (
            "DNS translates domain names into IP addresses. Resolution uses "
            "recursive resolvers, root servers, top-level-domain servers, and "
            "authoritative servers, with caching at each level."
        ),
        "example": (
            "Typing example.com triggers a DNS query that returns an IP "
            "address such as 93.184.216.34, which the browser then uses to "
            "connect."
        ),
        "why": (
            "DNS lets users use memorable names while the network routes by "
            "numeric addresses."
        ),
    },
    "the software development life cycle": {
        "definition": (
            "The SDLC covers requirements, design, implementation, testing, "
            "deployment, and maintenance. Waterfall runs these phases "
            "sequentially; agile methods iterate in short cycles."
        ),
        "example": (
            "A team might gather requirements, design an API, implement it, "
            "write tests, deploy to staging, and then release and monitor."
        ),
        "why": (
            "A clear life cycle reduces rework and makes quality activities "
            "explicit rather than accidental."
        ),
    },
    "unit testing": {
        "definition": (
            "A unit test checks one small piece of behaviour in isolation. It "
            "should be fast, deterministic, and independent of other tests."
        ),
        "example": (
            "A test for add(2, 3) == 5 verifies one function. A test for a "
            "password validator checks valid and invalid cases."
        ),
        "why": (
            "Unit tests catch regressions early and document expected "
            "behaviour, making refactoring safer."
        ),
    },
    "version control with Git": {
        "definition": (
            "Git tracks snapshots of a project as commits. Branches isolate "
            "work, merges combine changes, and remotes share history."
        ),
        "example": (
            "git checkout -b feature creates a branch, git add and git commit "
            "record a change, and a pull request reviews it before merging."
        ),
        "why": (
            "Version control enables collaboration, experimentation, and "
            "recovery from mistakes."
        ),
    },
    "gradient descent": {
        "definition": (
            "Gradient descent minimises a loss function by repeatedly moving "
            "parameters in the direction opposite to the gradient."
        ),
        "example": (
            "For a parameter w, the update is w = w - learning_rate * "
            "dLoss/dw. A large learning rate can overshoot; a small one learns "
            "slowly."
        ),
        "why": (
            "It is the core optimisation method behind training neural "
            "networks, including language models."
        ),
    },
    "backpropagation": {
        "definition": (
            "Backpropagation computes gradients of a loss with respect to every "
            "parameter using the chain rule, working backward through the "
            "network."
        ),
        "example": (
            "For a two-layer network, the gradient of the loss flows from the "
            "output layer to the hidden layer, reusing intermediate values from "
            "the forward pass."
        ),
        "why": (
            "It makes training deep networks computationally feasible because "
            "each parameter's gradient is computed efficiently."
        ),
    },
    "the attention mechanism": {
        "definition": (
            "Attention lets each token build a weighted summary of other "
            "tokens. Queries and keys produce scores, a softmax turns scores "
            "into weights, and the weights combine values."
        ),
        "example": (
            "In a causal language model, token t can attend only to tokens "
            "0..t. Multi-head attention runs several attention operations in "
            "parallel on different subspaces."
        ),
        "why": (
            "Attention lets models capture long-range dependencies without "
            "recurrence, which is why it is central to Transformers."
        ),
    },
    "cross-entropy loss": {
        "definition": (
            "Cross-entropy measures the difference between a predicted "
            "probability distribution and the true next token. For a one-hot "
            "target it reduces to negative log probability of the correct "
            "token."
        ),
        "example": (
            "If the model assigns probability 0.9 to the correct token, the "
            "loss is -log(0.9) ≈ 0.105. If it assigns 0.1, the loss is ≈ 2.303."
        ),
        "why": (
            "It strongly penalises confident wrong predictions and is the "
            "standard objective for language-model pretraining."
        ),
    },
    "perplexity": {
        "definition": (
            "Perplexity is the exponential of average cross-entropy loss. It "
            "can be interpreted as the effective number of equally likely "
            "choices the model is choosing among."
        ),
        "example": (
            "A validation loss of 2.0 corresponds to perplexity e^2 ≈ 7.39. "
            "Lower perplexity means the model assigns higher probability to "
            "the actual text."
        ),
        "why": (
            "It is a convenient, comparable summary of language-model quality, "
            "though it does not measure truthfulness or helpfulness."
        ),
    },
    "temperature and top-p sampling": {
        "definition": (
            "Temperature scales logits before softmax: lower values make the "
            "distribution sharper, higher values make it flatter. Top-p "
            "(nucleus) sampling keeps the smallest set of tokens whose "
            "cumulative probability reaches p."
        ),
        "example": (
            "temperature 0.2 is conservative, temperature 0.8 is balanced, and "
            "top_p 0.95 removes the long tail of unlikely tokens."
        ),
        "why": (
            "Sampling controls the trade-off between coherence and diversity "
            "during text generation."
        ),
    },
    "a study plan for placements": {
        "definition": (
            "A placement study plan should be specific, measurable, and "
            "balanced across DSA, core subjects, projects, and communication."
        ),
        "example": (
            "For a 12-week plan: six weeks of DSA (two topics per week), four "
            "weeks of DBMS/OS/CN revision, one week of project polishing, and "
            "one week of mock interviews. Review mistakes weekly."
        ),
        "why": (
            "A plan reduces anxiety and makes progress visible, but it should "
            "be adjusted when actual progress differs from the estimate."
        ),
    },
    "a technical interview answer": {
        "definition": (
            "A strong technical interview answer restates the problem, asks "
            "clarifying questions, discusses constraints, outlines an approach, "
            "analyses complexity, and then codes."
        ),
        "example": (
            "For a two-sum problem, clarify whether the array is sorted, "
            "propose a hash-map solution, explain O(n) time and O(n) space, "
            "then implement and test edge cases."
        ),
        "why": (
            "Interviewers evaluate reasoning and communication, not only the "
            "final code."
        ),
    },
    "a heap or priority queue": {
        "definition": (
            "A heap is a complete binary tree stored in an array where every "
            "parent is ordered before its children. A min-heap keeps the "
            "smallest key at the root and a max-heap keeps the largest. Insert "
            "and extract take O(log n), and peek is O(1)."
        ),
        "example": (
            "With the root at index 0, the children of i are 2i+1 and 2i+2. "
            "Insert appends the item and sifts it up; extract removes the root, "
            "moves the last item to the root, and sifts it down. Heaps back "
            "priority queues, Dijkstra's algorithm, and heapsort."
        ),
        "why": (
            "A heap gives fast access to the current minimum or maximum without "
            "keeping the whole collection sorted, which is what schedulers and "
            "graph algorithms need."
        ),
    },
    "graph representations": {
        "definition": (
            "A graph stores vertices and edges. An adjacency list keeps a list "
            "of neighbours per vertex; an adjacency matrix stores a V by V "
            "table of edge weights or booleans."
        ),
        "example": (
            "A sparse social network uses adjacency lists and O(V+E) space. A "
            "dense graph or frequent edge lookup uses a matrix, which takes "
            "O(V^2) space but answers whether an edge exists in O(1)."
        ),
        "why": (
            "The representation controls memory and the cost of operations, so "
            "it should match the graph's density and the queries you need."
        ),
    },
    "topological sorting": {
        "definition": (
            "A topological sort orders the vertices of a directed acyclic "
            "graph so every edge points from an earlier vertex to a later one. "
            "It exists only when the graph has no directed cycle."
        ),
        "example": (
            "Kahn's algorithm repeatedly removes a vertex with indegree zero "
            "and decreases its neighbours' indegrees. DFS postorder reversed "
            "also produces a topological order. Build systems use it to "
            "schedule tasks after their dependencies."
        ),
        "why": (
            "It turns dependency constraints into a valid execution order, "
            "which is essential for compilers, build tools, and course "
            "planning."
        ),
    },
    "Dijkstra's algorithm": {
        "definition": (
            "Dijkstra's algorithm finds shortest paths from one source in a "
            "graph with non-negative edge weights. It repeatedly settles the "
            "unsettled vertex with the smallest tentative distance."
        ),
        "example": (
            "With a binary heap the running time is O((V+E) log V). Distances "
            "start at infinity except for the source at zero. Relaxing an edge "
            "updates a neighbour when the new path is shorter."
        ),
        "why": (
            "It is the standard single-source shortest-path algorithm for maps "
            "and routing. It fails on negative edges, where Bellman-Ford is "
            "needed."
        ),
    },
    "recursion versus iteration": {
        "definition": (
            "Recursion solves a problem by calling the same function on a "
            "smaller input; iteration repeats a loop. Recursion uses the call "
            "stack, while iteration keeps explicit loop state."
        ),
        "example": (
            "Factorial can be written recursively as n * factorial(n-1) with "
            "base case 1, or iteratively with a running product. Deep recursion "
            "can overflow the stack; iteration avoids that overhead but may be "
            "less direct for tree-shaped problems."
        ),
        "why": (
            "Choosing the clearer form matters, but recursion must have a base "
            "case and must make progress toward it."
        ),
    },
    "memoization": {
        "definition": (
            "Memoization caches the results of expensive function calls and "
            "returns the cached result when the same inputs occur again. It is "
            "top-down dynamic programming."
        ),
        "example": (
            "Naive Fibonacci is exponential; memoized Fibonacci stores each "
            "F(n) once and runs in O(n) time and O(n) space. Tabulation "
            "computes the same table bottom-up."
        ),
        "why": (
            "It removes repeated work in problems with overlapping "
            "subproblems, but only helps when inputs are hashable and results "
            "are deterministic."
        ),
    },
    "binary search": {
        "definition": (
            "Binary search finds a target in a sorted array by comparing it "
            "with the middle element and discarding the half that cannot "
            "contain it. It takes O(log n) time."
        ),
        "example": (
            "With low=0 and high=n-1, compute mid=(low+high)//2, then set "
            "low=mid+1 or high=mid-1. Use low+(high-low)//2 to avoid overflow "
            "in fixed-width languages. The array must be sorted."
        ),
        "why": (
            "It is much faster than a linear scan on large sorted data, and it "
            "underlies search in databases and standard libraries."
        ),
    },
    "the CAP theorem": {
        "definition": (
            "The CAP theorem says a distributed data store cannot "
            "simultaneously guarantee consistency, availability, and partition "
            "tolerance. During a network partition it must choose between "
            "consistency and availability."
        ),
        "example": (
            "A CP system may reject writes during a partition to keep replicas "
            "consistent. An AP system keeps serving reads and writes and "
            "reconciles conflicts later. Partition tolerance is not optional "
            "in a real network."
        ),
        "why": (
            "It forces explicit trade-offs in distributed design. It is often "
            "oversimplified: real systems sit on a spectrum and can tune "
            "consistency per operation."
        ),
    },
    "SQL versus NoSQL": {
        "definition": (
            "SQL databases use tables, a fixed schema, joins, and ACID "
            "transactions. NoSQL databases include document, key-value, "
            "wide-column, and graph stores, usually with flexible schemas and "
            "horizontal scaling."
        ),
        "example": (
            "A banking ledger benefits from SQL transactions and constraints. "
            "A product catalogue or event log may use a document or key-value "
            "store for flexible fields and high write throughput."
        ),
        "why": (
            "The choice depends on consistency needs, query patterns, and "
            "scale. Many systems use several stores, often called polyglot "
            "persistence."
        ),
    },
    "database isolation levels": {
        "definition": (
            "Isolation levels control how concurrent transactions see each "
            "other's changes. The SQL standard defines read uncommitted, read "
            "committed, repeatable read, and serializable."
        ),
        "example": (
            "Read uncommitted allows dirty reads. Read committed prevents dirty "
            "reads but allows non-repeatable reads. Repeatable read prevents "
            "non-repeatable reads but may allow phantom rows. Serializable "
            "prevents all three, usually at a performance cost."
        ),
        "why": (
            "Higher isolation prevents anomalies but reduces concurrency. The "
            "right level balances correctness against throughput."
        ),
    },
    "a B-tree index": {
        "definition": (
            "A B-tree is a balanced multiway search tree designed for disk "
            "pages. Each node holds many keys and children, so the tree stays "
            "shallow. A B+ tree stores all keys in the leaves and links the "
            "leaves for range scans."
        ),
        "example": (
            "A database index on a column is often a B+ tree. Equality and "
            "range queries both take O(log n) page reads, and a range scan "
            "follows leaf links. Inserts and deletes split or merge nodes to "
            "keep the tree balanced."
        ),
        "why": (
            "Shallow trees mean few disk reads, which makes B-trees the default "
            "index for relational databases."
        ),
    },
    "caching": {
        "definition": (
            "A cache stores recently or frequently used data closer to the "
            "consumer. A hit serves the data quickly; a miss falls back to the "
            "slower source and usually populates the cache."
        ),
        "example": (
            "A web server caches responses, a CPU caches memory lines, and an "
            "application caches database rows. LRU evicts the least recently "
            "used entry, while a TTL expires entries after a fixed time."
        ),
        "why": (
            "Caching exploits locality to cut latency and load, but "
            "invalidation and staleness are the hard parts."
        ),
    },
    "a race condition": {
        "definition": (
            "A race condition occurs when the result depends on the "
            "unpredictable timing of concurrent operations. It usually "
            "involves unsynchronised access to shared mutable state."
        ),
        "example": (
            "Two threads both read counter, add one, and write back; one "
            "increment is lost. A mutex around the read-modify-write sequence, "
            "or an atomic increment, fixes it."
        ),
        "why": (
            "Races cause intermittent, hard-to-reproduce bugs. Shared state "
            "needs a clear ownership or synchronisation strategy."
        ),
    },
    "the TCP three-way handshake": {
        "definition": (
            "TCP opens a connection with three messages: the client sends SYN "
            "with an initial sequence number, the server replies SYN-ACK with "
            "its own sequence number and an acknowledgement, and the client "
            "sends ACK."
        ),
        "example": (
            "The handshake agrees on sequence numbers and confirms that both "
            "directions work. A two-way exchange would not let the client "
            "confirm that the server received its SYN-ACK. Connections close "
            "with FIN and ACK exchanges."
        ),
        "why": (
            "The handshake establishes reliable, ordered communication and "
            "protects against stale duplicate connection requests."
        ),
    },
    "symmetric versus asymmetric encryption": {
        "definition": (
            "Symmetric encryption uses one shared secret key for both "
            "encryption and decryption. Asymmetric encryption uses a public key "
            "to encrypt and a private key to decrypt, or a private key to sign "
            "and a public key to verify."
        ),
        "example": (
            "AES is symmetric and fast, so it encrypts bulk data. RSA or ECC is "
            "asymmetric and solves key distribution and signatures. TLS uses "
            "asymmetric cryptography to agree on a symmetric session key."
        ),
        "why": (
            "The hybrid approach gets the speed of symmetric encryption and the "
            "key-management benefits of asymmetric encryption."
        ),
    },
    "REST API design": {
        "definition": (
            "REST models an API as resources identified by URLs and "
            "manipulated with HTTP methods. It emphasises stateless requests, a "
            "uniform interface, and cacheable responses."
        ),
        "example": (
            "GET /students/42 reads a student, POST /students creates one, PUT "
            "or PATCH updates it, and DELETE removes it. Use status codes such "
            "as 200, 201, 204, 400, 404, and 500 consistently."
        ),
        "why": (
            "REST is simple and widely understood, but it is a style, not a "
            "strict protocol. For complex queries, GraphQL or RPC may fit "
            "better."
        ),
    },
    "containers versus virtual machines": {
        "definition": (
            "A virtual machine runs a full guest operating system on "
            "virtualised hardware. A container packages an application with "
            "its user-space dependencies and shares the host kernel."
        ),
        "example": (
            "Docker containers start in seconds and use less memory because "
            "they share the kernel. A hypervisor VM provides stronger "
            "isolation and can run a different kernel, but it is heavier."
        ),
        "why": (
            "Containers suit fast, dense deployment of many services; VMs suit "
            "strong isolation and heterogeneous operating systems."
        ),
    },
    "garbage collection": {
        "definition": (
            "Garbage collection automatically reclaims memory that a program "
            "can no longer reach. Tracing collectors start from roots such as "
            "stack references, mark reachable objects, and sweep the rest."
        ),
        "example": (
            "Generational collectors separate young and old objects because "
            "most objects die young. Mark-and-sweep can pause the program, "
            "while concurrent collectors reduce pauses. An unreachable "
            "reference cycle is still garbage."
        ),
        "why": (
            "GC removes manual-free bugs, but it has CPU and latency costs, and "
            "unintentional references can still cause memory leaks."
        ),
    },
}

EXTRA_EXAMPLES: List[Tuple[str, str]] = [
    (
        "I am a second-year CSE student. How should I start learning DSA?",
        "Start with arrays, strings, and basic complexity analysis. Implement "
        "linear search, binary search, and simple sorting from scratch. Then "
        "move to stacks, queues, linked lists, hash tables, trees, and graphs. "
        "For each topic, solve a few easy problems, write down the time and "
        "space complexity, and revisit mistakes. Consistency matters more than "
        "marathon sessions.",
    ),
    (
        "Explain the difference between a compiler and an interpreter.",
        "A compiler translates an entire program into machine code or another "
        "target form before execution. An interpreter executes source code "
        "statement by statement. Compilers usually produce faster programs and "
        "report errors before running; interpreters often give faster feedback "
        "and are convenient for scripting. Java uses a hybrid approach: javac "
        "compiles to bytecode and the JVM interprets or JIT-compiles it.",
    ),
    (
        "What is the difference between an abstract class and an interface in Java?",
        "An abstract class can hold state and provide partial implementations, "
        "and a class can extend only one abstract class. An interface declares "
        "a contract and a class can implement multiple interfaces. Use an "
        "abstract class when related classes share code or fields; use an "
        "interface when unrelated classes should share a capability.",
    ),
    (
        "How do I handle a null pointer exception in Java?",
        "Find where the reference is null before dereferencing it. Check "
        "constructor and method return values, use Objects.requireNonNull for "
        "preconditions, and prefer empty collections over null collections. "
        "Optional can express a possibly missing value in APIs. Avoid catching "
        "NullPointerException as normal control flow; fix the root cause.",
    ),
    (
        "What is the difference between WHERE and HAVING in SQL?",
        "WHERE filters individual rows before grouping. HAVING filters groups "
        "after GROUP BY and can use aggregate functions. For example, WHERE "
        "marks > 80 keeps rows for high-scoring students, while HAVING "
        "AVG(marks) > 80 keeps groups whose average exceeds 80.",
    ),
    (
        "Explain the difference between process and thread with an example.",
        "A process has its own address space; a thread shares its process's "
        "memory. A browser may use separate processes for tabs to isolate "
        "crashes, and multiple threads inside a tab to keep the UI responsive "
        "while loading resources. Shared memory makes threads fast but requires "
        "locks to avoid race conditions.",
    ),
    (
        "How does TCP ensure reliable delivery?",
        "TCP numbers bytes, acknowledges received data, retransmits lost "
        "segments, reorders out-of-order data, and uses flow control to avoid "
        "overwhelming the receiver. Congestion control adjusts the sending "
        "rate based on network feedback. The three-way handshake establishes "
        "sequence numbers before data flows.",
    ),
    (
        "What is the difference between GET and POST?",
        "GET requests a representation and should be safe and idempotent; its "
        "parameters are usually in the URL. POST submits data that may change "
        "server state and usually carries a body. Neither method is inherently "
        "secure: use HTTPS and never put secrets in URLs.",
    ),
    (
        "Give me a 4-week revision plan for DBMS and operating systems.",
        "Week 1: DBMS basics, ER modelling, keys, and normalisation. Week 2: "
        "SQL joins, indexes, transactions, ACID, and concurrency. Week 3: OS "
        "processes, threads, scheduling, synchronisation, and deadlocks. Week "
        "4: memory management, paging, file systems, and mixed practice. Spend "
        "the last two days on mock questions and reviewing weak areas.",
    ),
    (
        "How should I prepare for a technical interview?",
        "Practise explaining your reasoning aloud. For each problem, restate "
        "the input and output, ask about constraints, describe a brute-force "
        "approach, then improve it. Analyse time and space complexity. Write "
        "tests for edge cases. Review your own projects and be ready to discuss "
        "trade-offs. Mock interviews and sleep matter more than cramming.",
    ),
    (
        "What is overfitting in machine learning?",
        "Overfitting happens when a model learns training-specific noise and "
        "fails to generalise. Signs include low training loss but high "
        "validation loss. Common remedies are more data, data augmentation, "
        "regularisation, dropout, early stopping, and simpler models. Always "
        "evaluate on data that was not used for training.",
    ),
    (
        "Explain how a Transformer language model generates text.",
        "It converts text to tokens, embeds them, and passes them through "
        "Transformer blocks with causal self-attention. The final hidden state "
        "predicts a distribution over the next token. The model samples a "
        "token, appends it to the input, and repeats. Temperature, top-k, and "
        "top-p control how the token is chosen.",
    ),
]


def concept_variants(topic: str, parts: Dict[str, str]) -> List[dict]:
    """Ask about a concept in different ways and answer the question asked."""
    definition = parts["definition"]
    example = parts["example"]
    why = parts["why"]
    pairs = [
        (f"What is {topic}?", f"{definition} {why}"),
        (f"Explain {topic} for a college student.", f"{definition} {example} {why}"),
        (f"How does {topic} work?", f"{definition} {example}"),
        (f"Give a simple example of {topic}.", example),
        (f"Why is {topic} important?", f"{why} {definition}"),
        (f"Define {topic}.", definition),
    ]
    return [{"instruction": instruction, "response": response} for instruction, response in pairs]


def build_examples(seed: int = 42) -> Tuple[List[dict], List[dict]]:
    """Split by concept so validation measures unseen topics, not memorisation."""
    rng = random.Random(seed)
    topics = list(CONCEPTS.items())
    rng.shuffle(topics)
    split = max(1, int(len(topics) * 0.9))
    train_topics, val_topics = topics[:split], topics[split:]

    train: List[dict] = []
    val: List[dict] = []
    for group, rows in ((train_topics, train), (val_topics, val)):
        for topic, parts in group:
            rows.extend(concept_variants(topic, parts))

    extras = list(EXTRA_EXAMPLES)
    rng.shuffle(extras)
    extra_split = max(1, int(len(extras) * 0.9))
    train.extend(
        {"instruction": instruction, "response": response}
        for instruction, response in extras[:extra_split]
    )
    val.extend(
        {"instruction": instruction, "response": response}
        for instruction, response in extras[extra_split:]
    )

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def main() -> None:
    out_dir = default_processed_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    train, val = build_examples()
    print(
        f"Concepts: {len(CONCEPTS)} | extras: {len(EXTRA_EXAMPLES)} | "
        f"train: {len(train)} | val: {len(val)}"
    )

    for filename, rows in (("sft_train.jsonl", train), ("sft_val.jsonl", val)):
        with (out_dir / filename).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows):,} examples to {out_dir / filename}")


if __name__ == "__main__":
    main()
