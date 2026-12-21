# Data Structures and Complexity

## Big-O notation
Big-O notation describes how the running time or memory of an algorithm grows as the input size n grows. It ignores constant factors and keeps the dominant term, so 3n² + 5n is written O(n²).

## Arrays and linked lists
An array stores elements in contiguous memory, so reading the element at any index takes O(1) time. Inserting at the front of an array takes O(n) because every element must shift. A linked list stores nodes that point to the next node; inserting at the head is O(1), but finding the k-th element takes O(n).

## Hash tables
A hash table maps keys to values using a hash function that turns each key into a bucket index. Lookups, inserts and deletes take O(1) time on average. When two keys land in the same bucket it is called a collision, which is handled by chaining or open addressing. The load factor is the number of stored items divided by the number of buckets; tables resize when it grows too high.

## Binary search trees
In a binary search tree every node's left subtree holds smaller keys and its right subtree holds larger keys. Search, insert and delete take O(log n) time when the tree is balanced, but degrade to O(n) if the tree becomes a chain. Self-balancing trees such as AVL trees and red-black trees keep the height logarithmic.

## Stacks and queues
A stack is last-in, first-out (LIFO): the most recently added item is removed first, as in an undo history or a function call stack. A queue is first-in, first-out (FIFO), like people waiting in line, and is used in breadth-first search.

## Sorting
Merge sort divides the list in half, sorts each half and merges them, running in O(n log n) time in every case. Quicksort is usually faster in practice but has a worst case of O(n²) when the pivots are chosen badly.
