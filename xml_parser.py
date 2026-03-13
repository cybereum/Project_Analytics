"""XML parser for Microsoft Project schedule files."""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional

from config import ProjectConfig


@dataclass
class TaskData:
    """Represents a parsed project task."""

    uid: int
    task_id: int
    name: str
    duration: int = 0
    start_date: str = ""
    end_date: str = ""
    predecessors: list = field(default_factory=list)


def _parse_duration(duration_text: str, pattern: str) -> int:
    """Extract numeric duration from MS Project duration string (e.g. 'PT120H0M0S')."""
    matches = re.findall(pattern, duration_text)
    if matches:
        return int(matches[0])
    return 0


class ScheduleParser:
    """Parses Microsoft Project XML files into structured task data."""

    def __init__(self, config: ProjectConfig):
        self.config = config
        self._tree: Optional[ET.ElementTree] = None
        self._root: Optional[ET.Element] = None

    def load(self, xml_path: Optional[str] = None) -> None:
        """Load and parse the XML file."""
        path = xml_path or self.config.xml_file
        ET.register_namespace("", self.config.xml_namespace)
        self._tree = ET.parse(path)
        self._root = self._tree.getroot()

    @property
    def root(self) -> ET.Element:
        if self._root is None:
            raise RuntimeError("XML file not loaded. Call load() first.")
        return self._root

    def parse_tasks(self) -> list[TaskData]:
        """Parse all tasks from the XML schedule.

        Returns a list of TaskData with predecessors, durations, and dates.
        """
        tasks: list[TaskData] = []
        task_elements = self._find_task_elements()

        # Build a lookup: uid -> task element for predecessor duration lookups
        uid_to_element: dict[int, ET.Element] = {}
        for task_elem in task_elements:
            uid = int(task_elem[0].text)
            uid_to_element[uid] = task_elem

        for task_elem in task_elements:
            task = self._parse_single_task(task_elem, uid_to_element)
            if task is not None:
                tasks.append(task)

        return tasks

    def _find_task_elements(self) -> list[ET.Element]:
        """Find all Task elements in the XML."""
        elements = []
        for child in self.root:
            for child2 in child:
                if "Task" in child2.tag:
                    elements.append(child2)
        return elements

    def _parse_single_task(
        self, task_elem: ET.Element, uid_lookup: dict[int, ET.Element]
    ) -> Optional[TaskData]:
        """Parse a single task element into TaskData."""
        try:
            uid = int(task_elem[0].text)
        except (IndexError, TypeError, ValueError):
            return None

        task = TaskData(uid=uid, task_id=uid, name="")

        # Extract name (usually at index 2)
        try:
            task.name = task_elem[2].text or ""
        except IndexError:
            pass

        child_index = 0
        for child in task_elem:
            tag = child.tag

            if tag == "Duration" or (
                "RemainingDuration" in tag and "Manual" not in tag
            ):
                task.duration = _parse_duration(
                    task_elem[child_index].text or "",
                    self.config.duration_pattern,
                )

            elif tag == "Start" or "EarlyStart" in tag:
                if "Manual" not in tag and "Late" not in tag:
                    task.start_date = task_elem[child_index].text or ""

            elif tag == "Finish" or "EarlyFinish" in tag:
                if "Manual" not in tag and "Late" not in tag:
                    task.end_date = task_elem[child_index].text or ""

            elif "PredecessorLink" in tag:
                pred_uid = int(child[0].text)
                pred_duration = self._get_predecessor_duration(
                    pred_uid, uid_lookup
                )
                task.predecessors.append(
                    {"uid": pred_uid, "duration": pred_duration}
                )

            child_index += 1

        return task

    def _get_predecessor_duration(
        self, pred_uid: int, uid_lookup: dict[int, ET.Element]
    ) -> int:
        """Look up the duration of a predecessor task."""
        pred_elem = uid_lookup.get(pred_uid)
        if pred_elem is None:
            return 0

        child_index = 0
        for child in pred_elem:
            if "Duration" in child.tag:
                return _parse_duration(
                    pred_elem[child_index].text or "",
                    self.config.duration_pattern,
                )
            child_index += 1
        return 0

    def extract_schedule_dataframe(self, tasks: list[TaskData]):
        """Convert parsed tasks to a pandas DataFrame for schedule visualization."""
        import pandas as pd

        activities = []
        ids = []
        predecessor_ids = []
        start_dates = []
        end_dates = []
        durations = []

        for task in tasks:
            for pred in task.predecessors:
                activities.append(task.name)
                ids.append(str(task.uid))
                predecessor_ids.append(str(pred["uid"]))
                start_dates.append(task.start_date)
                end_dates.append(task.end_date)
                durations.append(pred["duration"])

        return pd.DataFrame(
            {
                "Activity": activities,
                "ID": ids,
                "Predecessor_ID": predecessor_ids,
                "Start_Date": start_dates,
                "End_Date": end_dates,
                "Duration": durations,
            }
        )
