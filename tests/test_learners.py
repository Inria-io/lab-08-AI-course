from lab08_core import check_bellman_backup, check_q_learning
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_lab_check():
    check_bellman_backup(bellman_backup)


def test_q_learning_passes_lab_check():
    check_q_learning(epsilon_greedy, q_update)
