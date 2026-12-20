"""Write an original, license-clean seed corpus for AbhiAI.

This corpus is written specifically for this project.  It is intentionally
small: it exists so the whole pipeline can be trained and verified on a
laptop CPU.  A real model should be trained on a much larger, carefully
curated educational corpus.
"""

from __future__ import annotations

from pathlib import Path

SECTIONS = {
    "programming_fundamentals.txt": """
Programming fundamentals
========================

A program is a sequence of instructions that a computer executes. Source code is written in a programming language and then translated into machine instructions by a compiler or executed by an interpreter. The choice of language affects syntax, performance, and the kind of problems that are convenient to solve, but the core ideas of sequencing, selection, and repetition appear in every language.

A variable is a named storage location. Its type tells the compiler or interpreter what kind of value it can hold and which operations are valid. Primitive types such as integers, floating-point numbers, characters, and booleans are usually stored directly, while objects and arrays are usually accessed through references. Understanding value versus reference semantics prevents many beginner bugs.

Control flow determines which statements run. An if statement chooses a branch based on a boolean condition. A loop repeats a block while a condition holds, or once for every element of a collection. A function packages a reusable computation behind a name, accepts parameters, and returns a result. Good functions have one clear responsibility and avoid hidden global state.

Debugging is a core skill. Read the error message, reproduce the bug with the smallest possible input, form a hypothesis, and test it. Print statements and a debugger both reveal intermediate values. Version control lets you experiment safely because you can always return to a known good state.

Testing checks that code behaves as intended. A unit test exercises one small piece of behaviour. An integration test checks that several components work together. Tests are most valuable when they are fast, deterministic, and focused on observable behaviour rather than implementation details.

Time complexity describes how the running time of an algorithm grows with input size. Space complexity describes memory growth. Big O notation keeps only the dominant term, so an algorithm that performs 3n^2 + 5n + 7 operations is O(n^2). Constants matter in practice, but asymptotic growth predicts which algorithm scales better on large inputs.

Recursion solves a problem by reducing it to smaller instances of the same problem. Every recursive function needs a base case that stops the recursion and a recursive case that makes progress toward the base case. The call stack stores each pending call, so deep recursion can overflow the stack.

An array stores elements in contiguous memory and supports O(1) access by index. Inserting or deleting in the middle costs O(n) because later elements must shift. A linked list stores nodes connected by pointers; insertion at a known node is O(1), but finding the node is O(n). Choosing a data structure is often a trade-off between access speed, update cost, and memory overhead.
""",
    "java_and_oop.txt": """
Java and object-oriented programming
====================================

Java is a statically typed, object-oriented language that runs on the Java Virtual Machine. Source code is compiled to bytecode, and the JVM translates bytecode to native instructions at runtime. This design supports the principle write once, run anywhere. Java manages memory automatically with a garbage collector, so programmers do not free objects manually.

A class is a blueprint for objects. It defines fields, which hold state, and methods, which define behaviour. An object is an instance of a class. The constructor initialises a new object. Access modifiers such as private, protected, and public control visibility and support encapsulation.

Encapsulation means hiding internal state behind a stable interface. A well-designed class exposes only the operations that make sense and keeps invariants valid. Private fields with getters and setters are a common pattern, but blindly generating getters and setters for every field does not automatically produce good design.

Inheritance lets one class reuse and specialise another. A subclass inherits fields and methods and can override behaviour. Inheritance models an is-a relationship. Composition models a has-a relationship and is often more flexible. Prefer composition when the relationship is not genuinely a subtype relationship.

Polymorphism lets one interface refer to multiple concrete implementations. At runtime, Java dispatches an overridden method based on the actual object type. This enables code such as a list of shapes where each shape computes its own area. Method overloading is compile-time polymorphism based on parameter types; method overriding is runtime polymorphism based on the object type.

An interface declares a contract without specifying implementation. A class implements the interface and promises to provide the required methods. Interfaces support loose coupling and make testing easier because a fake implementation can replace a real dependency.

An abstract class can contain both implemented and abstract methods. Use an abstract class when related classes share state or partial implementation. Use an interface when unrelated classes should share a capability. Modern Java interfaces can contain default methods, but they still cannot hold instance fields.

The Java collections framework provides lists, sets, maps, queues, and their implementations. ArrayList is a resizable array with fast random access. LinkedList is a doubly linked list with fast insertion at the ends. HashMap offers average O(1) lookup using hashing. TreeMap keeps keys sorted and offers O(log n) operations. Choose a collection based on the operations your program performs most often.

Exception handling separates error handling from normal logic. A try block contains code that may fail. A catch block handles a specific exception type. A finally block runs whether or not an exception occurs. Checked exceptions must be declared or handled; unchecked exceptions usually indicate programming errors. Do not catch an exception unless you can do something meaningful with it.
""",
    "python_and_scripting.txt": """
Python and scripting
====================

Python is a dynamically typed, interpreted language known for readable syntax and a large standard library. Variables are names bound to objects, and objects carry their own type. Python uses indentation to define blocks, which encourages consistent formatting.

Lists are ordered, mutable sequences. Tuples are ordered and immutable. Dictionaries map hashable keys to values and preserve insertion order in modern Python. Sets store unique elements and support fast membership tests. List comprehensions create a new list from an iterable in a compact expression.

Functions are first-class objects. They can be passed as arguments, returned from other functions, and stored in data structures. A decorator is a function that takes another function and returns a replacement, which is useful for logging, caching, and access control. Generators produce values lazily with the yield keyword and are memory-efficient for large streams.

Python's memory model uses reference counting plus a cyclic garbage collector. Mutating a list passed to a function is visible to the caller because the list object is shared. Rebinding the parameter name inside the function does not affect the caller's binding. Understanding this distinction prevents surprising aliasing bugs.

Virtual environments isolate project dependencies. A requirements file records the packages a project needs. Type hints such as list[int] and dict[str, float] do not change runtime behaviour, but they document intent and enable static analysis tools. Virtual environments and pinned dependencies make experiments reproducible.

Reading and writing files should use context managers so files close even when an error occurs. JSON is a convenient interchange format for structured data. For large datasets, stream records line by line instead of loading everything into memory. Measure before optimising; profiling reveals the actual bottleneck.

Common Python pitfalls include mutable default arguments, shadowing built-in names, comparing floats for exact equality, and relying on import order for side effects. A mutable default is created once and shared across calls, so use None and create a new object inside the function instead.
""",
    "dsa.txt": """
Data structures and algorithms
==============================

A data structure organises data so that required operations are efficient. An algorithm is a finite sequence of unambiguous steps that transforms input into output. The study of data structures and algorithms is about choosing representations and procedures that fit the problem's constraints.

Big O notation describes an upper bound on growth. If an algorithm examines every pair of elements, its running time is O(n^2). Binary search on a sorted array repeatedly halves the search interval and runs in O(log n). Hashing gives average O(1) insertion and lookup, but worst-case behaviour can degrade to O(n) if many keys collide.

A stack follows last-in, first-out order. Push adds an element and pop removes the most recent one. Stacks support function calls, undo systems, and depth-first search. A queue follows first-in, first-out order and supports breadth-first search and scheduling.

A linked list stores nodes with pointers. A singly linked list allows forward traversal only. A doubly linked list allows traversal in both directions and O(1) deletion when the node is known. Linked lists avoid shifting elements, but pointer chasing has poor cache locality compared with arrays.

A hash table maps keys to buckets using a hash function. Collisions are resolved by chaining or open addressing. A good hash function distributes keys uniformly. The load factor, the ratio of stored entries to buckets, affects performance; resizing keeps it under control.

A tree is a hierarchical structure with a root and child nodes. A binary search tree keeps smaller keys in the left subtree and larger keys in the right subtree, giving O(log n) search when balanced. An unbalanced tree degenerates into a linked list with O(n) operations. Self-balancing trees such as AVL trees and red-black trees maintain logarithmic height.

A heap is a complete binary tree that satisfies the heap property. A min-heap keeps the smallest element at the root, which makes it ideal for priority queues and Dijkstra's algorithm. Insertion and removal are O(log n), and finding the minimum is O(1).

A graph consists of vertices and edges. A graph can be directed or undirected, weighted or unweighted. Breadth-first search explores level by level and finds shortest paths in unweighted graphs. Depth-first search explores as far as possible before backtracking and supports cycle detection and topological sorting.

Sorting arranges elements in order. Bubble sort and insertion sort are simple but O(n^2). Merge sort divides the array, sorts each half, and merges them in O(n log n) time with O(n) extra space. Quicksort partitions around a pivot and is fast in practice, but its worst case is O(n^2). Python's built-in sort is a stable merge sort variant called Timsort.

Dynamic programming solves problems with overlapping subproblems by storing results. The approach requires an optimal substructure, meaning an optimal solution can be built from optimal solutions to subproblems. Memoisation caches recursive results; tabulation fills a table iteratively. Classic examples include Fibonacci numbers, the knapsack problem, and longest common subsequence.

Greedy algorithms make the locally best choice at each step. They are correct only when the problem has the greedy-choice property and optimal substructure. Activity selection is a classic greedy problem; the coin change problem is greedy for some coin systems but not others.
""",
    "dbms.txt": """
Database management systems
===========================

A database is an organised collection of data. A database management system, or DBMS, provides storage, querying, transactions, concurrency control, and access control. A relational database stores data in tables with rows and columns and uses SQL as its query language.

A relation is a table. A tuple is a row. An attribute is a column. A primary key uniquely identifies each row and cannot be null. A foreign key references a primary key in another table and enforces referential integrity. Keys connect relations and prevent inconsistent data.

SQL is declarative: you describe the result you want, and the query planner chooses an execution strategy. SELECT retrieves columns, FROM names tables, WHERE filters rows, GROUP BY groups rows for aggregation, HAVING filters groups, and ORDER BY sorts the result. JOIN combines rows from related tables. An inner join keeps matching rows; a left join keeps all rows from the left table and fills unmatched right columns with nulls.

Normalisation reduces redundancy and update anomalies. First normal form requires atomic values. Second normal form removes partial dependencies on a composite key. Third normal form removes transitive dependencies. Boyce-Codd normal form strengthens third normal form for certain dependencies. Normalisation is a design discipline, not a goal by itself; analytical systems sometimes denormalise deliberately for performance.

A transaction is a unit of work that should be atomic. ACID describes the guarantees: atomicity means all-or-nothing, consistency means valid state transitions, isolation means concurrent transactions do not interfere incorrectly, and durability means committed data survives failures. Isolation levels trade consistency against concurrency. Serializable is the strongest level; read committed is common in practice.

Indexes speed up lookups at the cost of extra storage and slower writes. A B-tree index supports range queries and equality searches in logarithmic time. A hash index is efficient for equality but not ranges. The query planner uses statistics to choose between a sequential scan and an index scan. Adding an index without measuring can make writes slower without helping reads.

NoSQL databases relax the relational model for specific workloads. Document stores keep JSON-like documents, key-value stores map keys to opaque values, column-family stores optimise wide sparse tables, and graph databases emphasise relationships. The choice depends on access patterns, consistency requirements, and scale.

Concurrency control prevents lost updates and dirty reads. Locks, timestamps, and multiversion concurrency control are common techniques. Deadlocks occur when transactions wait on each other in a cycle; databases detect and abort one transaction to break the cycle. Good schema design and short transactions reduce contention.
""",
    "operating_systems.txt": """
Operating systems
=================

An operating system manages hardware resources and provides abstractions to programs. It schedules the CPU, allocates memory, organises files, and mediates access to devices. The kernel is the privileged core of the operating system. User programs run in unprivileged mode and request kernel services through system calls.

A process is a running program with its own virtual address space, registers, and execution state. A thread is a unit of execution within a process. Threads in the same process share memory, which makes communication fast but requires synchronisation. A context switch saves the state of one process or thread and restores another.

CPU scheduling decides which runnable task runs next. First-come first-served is simple but can cause long waiting times. Shortest-job-first minimises average waiting time when runtimes are known. Round-robin gives each task a time slice and provides fairness. Priority scheduling can starve low-priority tasks; aging gradually raises their priority.

Virtual memory gives each process the illusion of a large, contiguous address space. Pages are mapped to physical frames through a page table. A page fault occurs when a referenced page is not in memory; the operating system loads it from disk. The translation lookaside buffer caches recent virtual-to-physical translations.

Paging divides memory into fixed-size pages and frames. Segmentation divides memory into variable-size logical segments. Page replacement algorithms decide which page to evict when memory is full. Least recently used is a good approximation of future locality, but exact LRU is expensive; clock algorithms approximate it efficiently.

A file system organises persistent data into files and directories. It tracks metadata such as permissions, size, and timestamps, and maps logical file offsets to disk blocks. Journaling file systems record intended changes before applying them, which speeds recovery after a crash.

Concurrency introduces race conditions when multiple threads access shared data without synchronisation. A mutex provides mutual exclusion. A semaphore controls access to a limited number of resources. Monitors combine locks and condition variables. Deadlock requires four conditions: mutual exclusion, hold and wait, no preemption, and circular wait. Breaking any one condition prevents deadlock.

Inter-process communication lets processes exchange data. Pipes provide a byte stream between related processes. Message queues send discrete messages. Shared memory is fast but requires synchronisation. Sockets support communication across machines and form the basis of networked applications.
""",
    "computer_networks.txt": """
Computer networks
=================

A computer network connects devices so they can exchange data. The OSI model describes networking in seven layers: physical, data link, network, transport, session, presentation, and application. The TCP/IP model is more practical and groups these into link, internet, transport, and application layers.

The physical layer transmits bits over a medium. The data link layer frames bits and handles local delivery using MAC addresses. The network layer routes packets between networks using IP addresses. The transport layer provides end-to-end communication. The application layer contains protocols such as HTTP, DNS, and SMTP.

IP addresses identify interfaces. IPv4 uses 32-bit addresses; IPv6 uses 128-bit addresses. A subnet mask separates the network prefix from the host portion. Routing tables tell routers where to forward packets. A router connects different networks and chooses paths based on destination addresses.

TCP provides reliable, ordered, connection-oriented communication. It uses sequence numbers, acknowledgements, retransmissions, and flow control. A three-way handshake establishes a connection, and a four-step exchange closes it. TCP congestion control adapts the sending rate to network conditions.

UDP is connectionless and unreliable, but it has low overhead and no head-of-line blocking. It is suitable for real-time audio, video, and DNS queries where speed matters more than perfect reliability. QUIC builds reliable streams on top of UDP and is used by modern HTTP/3.

HTTP is a request-response protocol. A client sends a method, path, headers, and optional body. A server returns a status code, headers, and a body. HTTPS uses TLS to provide confidentiality, integrity, and authentication. Stateless HTTP uses cookies and tokens to maintain sessions.

DNS translates human-readable domain names into IP addresses. Resolution proceeds through recursive resolvers, root servers, top-level-domain servers, and authoritative servers. Caching at multiple levels reduces latency and load.

A local area network connects devices in a limited area, often using Ethernet or Wi-Fi. A wide area network spans larger distances. Network topology describes how devices are arranged: star, bus, ring, mesh, and hybrid. Switches forward frames within a LAN; routers forward packets between networks.

Congestion occurs when demand exceeds capacity. Congestion control reduces sending rates; flow control prevents a fast sender from overwhelming a slow receiver. Latency is the time for data to travel; bandwidth is the maximum data rate. Throughput is the actual achieved rate. These quantities are related but not identical.
""",
    "software_engineering.txt": """
Software engineering
====================

Software engineering is the disciplined development of reliable software. It covers requirements, design, implementation, testing, deployment, and maintenance. Most software cost is spent after the first release, so maintainability and clarity matter as much as raw feature speed.

The software development life cycle describes phases from requirements to retirement. Waterfall proceeds sequentially. Iterative and incremental methods deliver working software in small increments. Agile methods emphasise collaboration, feedback, and responding to change. Scrum uses short sprints, a product backlog, daily stand-ups, and retrospectives. Kanban visualises work and limits work in progress.

Requirements describe what the system should do and the constraints it must satisfy. Functional requirements describe behaviour. Non-functional requirements describe qualities such as performance, security, usability, and availability. Ambiguous requirements cause expensive rework, so clarify acceptance criteria early.

Software design decomposes a system into modules with clear responsibilities. Coupling measures how much modules depend on each other; low coupling is desirable. Cohesion measures how focused a module is; high cohesion is desirable. Design patterns such as factory, observer, strategy, and adapter provide reusable solutions to recurring design problems, but patterns should not be applied mechanically.

Version control tracks changes and enables collaboration. Git stores snapshots as commits. Branches isolate work, and merges integrate changes. Small, focused commits with clear messages make history easier to understand. Code review catches defects, shares knowledge, and improves consistency.

Testing increases confidence that software behaves correctly. Unit tests check small units in isolation. Integration tests check interactions. End-to-end tests exercise complete workflows. Test-driven development writes a failing test before the implementation. Property-based testing generates many inputs and checks invariants. Tests should be deterministic and independent.

Continuous integration automatically builds and tests changes. Continuous delivery keeps the software in a deployable state. DevOps combines development and operations to shorten feedback loops. Monitoring and logging reveal production behaviour. Incident reviews focus on systemic causes rather than blaming individuals.

Technical debt is the future cost of shortcuts. Some debt is reasonable when it enables learning or speed, but unmanaged debt slows development. Refactoring improves internal structure without changing external behaviour. Documentation, clear naming, and automated tests are the best defence against decay.
""",
    "mathematics.txt": """
Mathematics for computer science
================================

Discrete mathematics studies structures that are countable or separate. Sets, relations, functions, logic, graphs, and combinatorics are foundational for computer science. A set is an unordered collection of distinct elements. The Cartesian product of sets A and B is the set of ordered pairs whose first element comes from A and second from B.

Propositional logic represents statements with variables and connectives: AND, OR, NOT, implication, and equivalence. A truth table enumerates all assignments. A tautology is true under every assignment. Logical equivalences allow simplification. De Morgan's laws state that NOT (A AND B) equals (NOT A) OR (NOT B), and similarly for OR.

A graph consists of vertices and edges. Directed graphs have ordered edges; undirected graphs do not. A path is a sequence of adjacent vertices. A cycle returns to its starting vertex. A tree is a connected acyclic graph. Graph theory models networks, dependencies, and scheduling.

Combinatorics counts arrangements. The number of permutations of n distinct items is n factorial. The number of ways to choose k items from n without regard to order is the binomial coefficient n choose k, equal to n! divided by k!(n-k)!. The pigeonhole principle states that if more items than containers are placed into containers, at least one container holds more than one item.

Probability assigns numbers between zero and one to events. The probability of the union of two events equals the sum of their probabilities minus the probability of their intersection. Conditional probability measures the chance of an event given that another event occurred. Bayes' theorem relates conditional probabilities and is central to classification and inference.

Linear algebra studies vectors and linear transformations. A vector is an ordered list of numbers. A matrix represents a linear transformation. Matrix multiplication composes transformations. The dot product measures alignment between vectors. Eigenvalues and eigenvectors describe directions that a transformation only scales. These ideas underpin computer graphics, machine learning, and scientific computing.

Calculus studies continuous change. A derivative measures the instantaneous rate of change. A gradient collects partial derivatives and points in the direction of steepest increase. Gradient descent moves in the opposite direction to reduce a loss function. The chain rule lets us differentiate composed functions, which is the basis of backpropagation.

Statistics summarises and infers from data. The mean is the arithmetic average. The median is the middle value. Variance measures spread around the mean. Standard deviation is the square root of variance. A normal distribution is symmetric and bell-shaped. Correlation measures association, not causation. Sampling bias can make conclusions unreliable even when the arithmetic is correct.
""",
    "placement_preparation.txt": """
Placement preparation for computer science students
===================================================

Placement preparation combines fundamentals, problem solving, projects, and communication. Start early and practise consistently rather than cramming. A realistic plan allocates time to data structures and algorithms, core subjects, programming language details, projects, and mock interviews.

Data structures and algorithms are central to coding interviews. Cover arrays, strings, linked lists, stacks, queues, hash tables, trees, heaps, graphs, sorting, searching, recursion, dynamic programming, and greedy algorithms. For each topic, learn the idea, implement it from scratch, analyse time and space complexity, and solve representative problems.

Core computer science subjects appear in technical interviews. For DBMS, revise normalisation, SQL joins, indexes, transactions, and ACID. For operating systems, revise processes, threads, scheduling, deadlocks, virtual memory, and concurrency. For computer networks, revise the OSI and TCP/IP models, HTTP, DNS, TCP versus UDP, and routing. For software engineering, revise the life cycle, testing, version control, and design patterns.

Programming language questions test depth, not trivia. In Java, understand the JVM, garbage collection, collections, interfaces, abstract classes, exceptions, generics, and concurrency. In Python, understand data models, generators, decorators, context managers, and the difference between mutable and immutable objects. In C and C++, understand pointers, memory layout, references, and object lifetime.

Projects should demonstrate engineering decisions. A good project has a clear problem statement, a working demo, tests, a README, and a discussion of trade-offs. Be prepared to explain why you chose a particular data structure, how you handled failures, and what you would improve with more time. Depth in one project is usually more convincing than many shallow projects.

Communication matters. In an interview, restate the problem, ask clarifying questions, discuss constraints, outline an approach, analyse complexity, and then code. Talk through trade-offs. If you get stuck, explain what you are thinking and what you would try next. A clear partial solution is better than silent guessing.

Mock interviews reduce anxiety and reveal gaps. Practise on a whiteboard or a shared editor. Time yourself. Review mistakes and add them to a personal revision list. Sleep, exercise, and a consistent schedule improve performance more than last-minute cramming.

A study plan should be specific and measurable. For example, spend six weeks on data structures, four weeks on core subjects, two weeks on projects, and two weeks on mock interviews. Each week, set a small number of problems and a revision goal. Track completion honestly and adjust the plan when reality differs from the estimate.
""",
}


def main() -> None:
    out_dir = Path("data/raw/seed")
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for filename, content in SECTIONS.items():
        text = content.strip() + "\n"
        (out_dir / filename).write_text(text, encoding="utf-8")
        total += len(text)
    (out_dir / "ATTRIBUTION.md").write_text(
        "# Seed corpus\n\n"
        "This corpus was written originally for the AbhiAI project.\n"
        "It may be used and modified freely for this project.\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(SECTIONS)} seed files ({total:,} chars) to {out_dir}")


if __name__ == "__main__":
    main()
