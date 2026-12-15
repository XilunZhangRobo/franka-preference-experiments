import unittest
from itertools import combinations

from tools.accessible_shelf_study import book_exchanges


class BookFeedbackTest(unittest.TestCase):
    def test_all_seven_book_layouts_move_only_misplaced_books(self):
        order = tuple("ABCDEFG")
        for marked_positions in combinations(range(7), 3):
            marked = {order[i] for i in marked_positions}
            with self.subTest(marked=marked):
                pairs = book_exchanges(order, marked)
                self.assertEqual(len(pairs), len(marked - set(order[:3])))
                moved = [book for pair in pairs for book in pair]
                self.assertEqual(len(set(moved)), len(moved))
                result = list(order)
                for displaced, current in pairs:
                    target, source = order.index(displaced), order.index(current)
                    result[target], result[source] = current, displaced
                self.assertEqual(set(result[:3]), marked)
                for i, book in enumerate(order):
                    if (i < 3) == (book in marked):
                        self.assertEqual(result[i], book)

    def test_distant_book_goes_to_its_destination_in_one_exchange(self):
        self.assertEqual(book_exchanges(list("ABCDEFG"), set("BCG")), [("A", "G")])
