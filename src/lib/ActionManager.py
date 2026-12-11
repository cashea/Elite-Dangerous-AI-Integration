from hashlib import md5
from collections.abc import Iterator
import json
import random
from typing import Any, Callable, Literal

from openai.types.chat import ChatCompletionMessageFunctionToolCall
from pydantic import BaseModel


from .Database import KeyValueStore
from .Logger import log
import traceback

# Type alias for projected states dictionary
ProjectedStates = dict[str, BaseModel]


class ActionManager:
    _cache_generation: int = 0

    @staticmethod
    def clear_action_cache():
        """clear action cache"""
        action_cache: KeyValueStore = KeyValueStore("action_cache")
        action_cache.delete_all()
        ActionManager._cache_generation += 1
    
    def __init__(self):
        self.actions: dict[str, dict[str, Any]] = {}
        self.action_cache = KeyValueStore("action_cache")
        self.allowed_actions: dict[str, bool] = {}
        self._tool_json_cache: dict[int, tuple[dict, str]] = {}
        self._cache_mem: dict[str, Any] | None = None
        self._cache_mem_gen: int = -1

    def set_allowed_actions(self, allowed_actions: dict[str, bool] | None):
        """Set enabled states by permission key. Missing keys are disabled."""
        self.allowed_actions = allowed_actions if isinstance(allowed_actions, dict) else {}

    def getToolsList(self, active_mode: str, uses_actions: bool, uses_web_actions: bool, uses_ui_actions: bool, allowed_actions: dict[str, bool] | None = None, in_station: bool = False):
        """return list of functions as passed to gpt"""

        actions = self.actions.values()
        valid_actions = []
        action_permissions = allowed_actions if isinstance(allowed_actions, dict) else {}
        for action in actions:
            is_enabled = action.get("is_enabled")
            if is_enabled is not None and not is_enabled():
                continue
            permission_key = action.get("permission")
            if permission_key and action_permissions.get(permission_key) is not True:
                continue
            if uses_actions:
                # enable correct actions for game mode
                action_type = action.get("type")
                if action_type == active_mode or (
                    isinstance(action_type, list) and active_mode in action_type
                ):
                    valid_actions.append(action.get("tool"))
                # enable correct actions for extended game mode
                elif active_mode in ('mainship', 'fighter', 'nomad'):
                    if action.get("type") == 'ship':
                        valid_actions.append(action.get("tool"))
                # enable actions that require the commander to be docked
                if active_mode == 'mainship' and in_station and action.get("type") == 'in_station':
                    valid_actions.append(action.get("tool"))
                # enable vision capabilities
                if action.get("type") == 'global':
                    valid_actions.append(action.get("tool"))
            if uses_web_actions:
                # enable web tools
                if action.get("type") == 'web':
                    valid_actions.append(action.get("tool"))

            if uses_ui_actions:
                if action.get("type") == 'ui':
                    valid_actions.append(action.get("tool"))

        return valid_actions
    
    def getActionDesc(self, tool_call: ChatCompletionMessageFunctionToolCall, projected_states: ProjectedStates):
        """ summarize functions input as text """
        if tool_call.function.name in self.actions:
            action_descriptor = self.actions.get(tool_call.function.name)
            function_args = json.loads(tool_call.function.arguments if tool_call.function.arguments else "null")
            input_template = action_descriptor.get("input_template")
            if input_template:
                input_desc = input_template(function_args, projected_states)
                # filter all duplicate whitespaces
                input_desc = ' '.join(input_desc.split())
                return input_desc
        return None
    

    def runAction(
        self,
        tool_call: ChatCompletionMessageFunctionToolCall,
        projected_states: ProjectedStates,
        processing_callback: Callable[[str, str, object], None] | None = None,
    ):
        """get function response and fetch matching python function, then call function using arguments provided"""
        function_result = None

        function_name = tool_call.function.name
        function_descriptor = self.actions.get(function_name)
        if function_descriptor and (
            function_descriptor.get("is_enabled") is None or function_descriptor["is_enabled"]()
        ):
            function_to_call = function_descriptor.get("method")
            function_args = json.loads(tool_call.function.arguments if tool_call.function.arguments else "null")

            try:
                function_result = function_to_call(function_args, projected_states)
                if isinstance(function_result, Iterator):
                    final_result: Any = None
                    while True:
                        try:
                            processing_result = next(function_result)
                        except StopIteration as stop:
                            final_result = stop.value
                            break
                        if processing_callback:
                            processing_callback(tool_call.id, function_name, processing_result)
                    function_result = final_result
            except Exception as e:
                log("debug", "An error occurred during function:", e, traceback.format_exc())
                function_result = "ERROR: " + repr(e)
        else:
            function_result = f"ERROR: Function {function_name} does not exist or is disabled!"

        return {
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": function_name,
            "content": function_result,
        }

    # register function
    def registerAction(
        self, name, description, parameters, 
        method: Callable[[dict, dict], object], 
        action_type="ship", 
        permission: str | None = None,
        input_template: Callable[[dict, dict], str] | None = None, 
        cache_prefill: dict[str, dict] | None = None,
        is_enabled: Callable[[], bool] | None = None,
    ):
        """
            register action with name, description, parameters and method
            input_template is a function that takes the function arguments and projected states and returns a string
            cache_prefill is a dictionary of user input and arguments to prefill the cache with
            is_enabled optionally checks live availability before listing or executing an action
        """
        if permission and self.allowed_actions.get(permission) is not True:
            log("debug", f"Action '{name}' skipped registration due to missing permission '{permission}'")
            return

        self.actions[name] = {
            "method": method,
            "type": action_type,
            "permission": permission,
            "is_enabled": is_enabled,
            "input_template": input_template,
            "tool": {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }
        }
        if cache_prefill is not None:
            for user_input, arguments in cache_prefill.items():
                #log('debug', 'Cache: prefilling', name, user_input, arguments)
                self.prefill_action_in_cache(user_input, ChatCompletionMessageFunctionToolCall(
                    type="function",
                    id=str(random.randint(100000, 999999)),
                    function={  # pyright: ignore[reportArgumentType]
                        "name": name,
                        "description": description,
                        "arguments": json.dumps(arguments)
                    }
                ), self.actions[name].get("tool"))

    def clean_user_input(self, user_input: str) -> str:
        """
            clean user input, remove whitespaces, convert to lowercase, remove all symbols
        """
        user_input = user_input.lower().strip()
        user_input = ''.join(e for e in user_input if e.isalnum())
        return user_input

    def _ensure_cache_mem(self) -> dict[str, Any]:
        if self._cache_mem is None or self._cache_mem_gen != ActionManager._cache_generation:
            self._cache_mem = self.action_cache.get_all()
            self._cache_mem_gen = ActionManager._cache_generation
        return self._cache_mem

    def _tool_json(self, tool: dict) -> str:
        cached = self._tool_json_cache.get(id(tool))
        if cached is not None and cached[0] is tool:
            return cached[1]
        serialized = json.dumps(tool)
        if len(self._tool_json_cache) > 256:
            self._tool_json_cache.clear()
        self._tool_json_cache[id(tool)] = (tool, serialized)
        return serialized

    def hash_action_input(self, user_input: str, tool: dict) -> str:
        """
            hash user input
        """
        cleaned = self.clean_user_input(user_input)
        payload = f"[{json.dumps(cleaned)}, {self._tool_json(tool)}]"
        return md5(payload.encode()).hexdigest()

    def predict_action(self, user_input: str, tool_list) -> list[ChatCompletionMessageFunctionToolCall] | None:
        """
            predict action based on user input and available tools
        """
        cache_mem = self._ensure_cache_mem()
        if not cache_mem:
            return None
        cleaned = self.clean_user_input(user_input)
        cleaned_json = json.dumps(cleaned)
        for tool in tool_list:
            input_hash = md5(f"[{cleaned_json}, {self._tool_json(tool)}]".encode()).hexdigest()
            prediction = cache_mem.get(input_hash)
            if prediction is not None and prediction.get("status") == "confirmed":
                new_id = str(random.randint(100000, 999999))
                tool_call = ChatCompletionMessageFunctionToolCall(
                    type="function",
                    id=new_id,
                    function=prediction.get("function")
                )
                log("debug", f"Cache: Action prediction found in cache with hash {input_hash}, returning tool call {new_id}")
                return [tool_call]
                
        return None

    def suggest_action_for_cache(self, user_input: str, action: ChatCompletionMessageFunctionToolCall, tool_list):
        """
            suggest action for cache
        """
        tool = None
        for t in tool_list:
            if t.get("function").get("name") == action.function.name:
                tool = t
                break
        
        if tool is None:
            log("debug", "Cache: No tool found for action suggestion")
            return
        
        cache_mem = self._ensure_cache_mem()
        input_hash = self.hash_action_input(user_input, tool)
        if cache_mem.get(input_hash) is not None:
            return
        
        entry = {
            "status": "pending",
            "input": user_input,
            "function": {
                "name": action.function.name,
                "arguments": action.function.arguments
            }
        }
        self.action_cache.set(input_hash, entry)
        cache_mem[input_hash] = entry
        log("info", f"Cache: Action {action.function.name} suggested for cache with hash {input_hash}")
    
    def confirm_action_in_cache(self, user_input: str, action: ChatCompletionMessageFunctionToolCall, tool_list):
        """
            confirm action in cache
        """
        tool = None
        for t in tool_list:
            if t.get("function").get("name") == action.function.name:
                tool = t
                break
        
        if tool is None:
            log("debug", "Cache: No tool found for action confirmation")
            return
        
        cache_mem = self._ensure_cache_mem()
        input_hash = self.hash_action_input(user_input, tool)
        suggested_action = cache_mem.get(input_hash)
        if suggested_action is None:
            log("debug", "Cache: Action not in cache, cannot confirm")
            return

        if suggested_action.get("function") != action.function.model_dump():
            log("debug", "Cache: Suggested action function does not match")
            self.action_cache.delete(input_hash)
            cache_mem.pop(input_hash, None)
            log("debug", "Cache: Deleted action from cache due to mismatch")
            return

        entry = {
            "status": "confirmed",
            "input": user_input,
            "function": {
                "name": action.function.name,
                "arguments": action.function.arguments
            }
        }
        self.action_cache.set(input_hash, entry)
        cache_mem[input_hash] = entry
        log("info", f"Cache: Action {action.function.name} confirmed in cache with hash {input_hash}")

    def prefill_action_in_cache(self, user_input: str, action: ChatCompletionMessageFunctionToolCall, tool):
        """
            prefill action cache with user input and action
        """
        cache_mem = self._ensure_cache_mem()
        input_hash = self.hash_action_input(user_input, tool)
        if cache_mem.get(input_hash) is not None:
            return
        
        entry = {
            "status": "confirmed",
            "input": user_input,
            "function": {
                "name": action.function.name,
                "arguments": action.function.arguments
            }
        }
        self.action_cache.set(input_hash, entry)
        cache_mem[input_hash] = entry
        log("info", f"Cache: Action {action.function.name} prefilled in cache with hash {input_hash}")

    def has_action_in_cache(self, user_input: str, action: ChatCompletionMessageFunctionToolCall, tool_list) -> Literal["suggested", "confirmed", False]:
        """
            check if there is a suggested action in cache
        """
        tool = None
        for t in tool_list:
            if t.get("function").get("name") == action.function.name:
                tool = t
                break

        if tool is None:
            log("debug", "Cache: No tool found for action suggestion")
            return False

        cache_mem = self._ensure_cache_mem()
        input_hash = self.hash_action_input(user_input, tool)
        cached = cache_mem.get(input_hash)
        if cached is not None:
            return cached.get("status")
        log("debug", "Cache: No suggested action found in cache")
        return False
