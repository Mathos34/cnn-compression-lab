"""Unit tests for the teacher and student CNN architectures."""
import torch

from src.model import StudentCNN, TeacherCNN, count_params


def test_count_params_matches_named_sum():
    teacher = TeacherCNN(in_ch=1, n_classes=10)
    expected = sum(p.numel() for p in teacher.parameters() if p.requires_grad)
    assert count_params(teacher) == expected


def test_teacher_is_larger_than_student():
    teacher = TeacherCNN(in_ch=1)
    student = StudentCNN(in_ch=1)
    assert count_params(teacher) > count_params(student)
    # Student is roughly 4x smaller (see README); allow generous bounds.
    assert count_params(teacher) > 2 * count_params(student)


def test_teacher_forward_returns_n_classes_logits():
    teacher = TeacherCNN(in_ch=1, n_classes=10)
    teacher.eval()
    x = torch.zeros(3, 1, 28, 28)
    with torch.no_grad():
        out = teacher(x)
    assert out.shape == (3, 10)


def test_student_forward_returns_n_classes_logits():
    student = StudentCNN(in_ch=1, n_classes=10)
    student.eval()
    x = torch.zeros(2, 1, 28, 28)
    with torch.no_grad():
        out = student(x)
    assert out.shape == (2, 10)


def test_teacher_accepts_three_channel_input():
    teacher = TeacherCNN(in_ch=3, n_classes=10)
    teacher.eval()
    x = torch.zeros(1, 3, 32, 32)
    with torch.no_grad():
        out = teacher(x)
    assert out.shape == (1, 10)
