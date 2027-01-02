import json
from datetime import datetime
from typing import Any, AsyncIterator, Dict, List, Optional, Union

from exodus.core.models.agent import AgentDefinition, HandoffRequest
from exodus.core.models.events import AgentChange, ToolCallEvent, ToolResultEvent
from exodus.core.models.llm import LLMProvider
from exodus.core.models.memory import MemoryManager, Message
from exodus.core.registries import agent_registry, tool_registry
from exodus.core.scope import ScopeViolation
from exodus.core.tools.tool_executor import ToolExecutor
from exodus.logs import logger
from exodus.settings import DEFAULT_MAX_ITERATIONS, settings


class AgentEngine:
    def __init__(
        self,
        llm_provider: LLMProvider,
        memory_manager: MemoryManager,
        tool_executor: ToolExecutor,
        agent_definition: AgentDefinition,
        initial_loop_count: int = 0,
        approval_callback=None,
    ):
        logger.info(f"Using settings file: {settings.settings_file_path()}")
        self.llm_provider = llm_provider
        self.memory_manager = memory_manager
        self.tool_executor = tool_executor
        self.agent_definition = agent_definition
        ### Optional callback (target, tool_name, tool_args) -> bool used ONLY in
        ### interactive chat to ask the operator whether to authorize an out-of-scope
        ### target. None (e.g. automated mode) means "no approval" -> block.
        self.approval_callback = approval_callback
        self.tools_schema = self._build_tools_schema()
        self.handoff_tools_schema = self._build_handoff_tools()
        ### Combine regular tools and handoff tools
        self.all_tools_schema = self.tools_schema + self.handoff_tools_schema
        self.loop_count = initial_loop_count

    def _build_tools_schema(self) -> List[Dict[str, Any]]:
        """Build OpenAI-compatible tools schema from registered tools"""
        tools = []
        for tool_name in self.agent_definition.tools:
            try:
                tool_func = self.tool_executor.tool_registry.get_tool(tool_name)
                if hasattr(tool_func, "openai_tool_def"):
                    tools.append(tool_func.openai_tool_def)
                else:
                    logger.warning(f"Tool {tool_name} does not have openai_tool_def attribute")
            except Exception as e:
                logger.error(f"Failed to get tool schema for {tool_name}: {e}")

        return tools

    @staticmethod
    def _adjust_compress_boundary(messages, num_to_compress):
        """Move the compression boundary forward so it never falls in the middle of a
        tool_call/tool group.

        A group is an assistant message carrying ``tool_calls`` followed by N
        ``role="tool"`` replies (one per tool_call_id). If the boundary landed between
        the assistant and some of its tool replies, the KEPT side would start with
        orphan ``role="tool"`` messages (their assistant summarized away) and the next
        API call would 400. Advancing past any leading ``tool`` messages pushes the
        whole split group into the summarized side, keeping both sides valid.

        Only ever increases the index, and never past ``len(messages)`` (defensive:
        if every remaining message were a tool reply).
        """
        total = len(messages)
        while num_to_compress < total and messages[num_to_compress].role == "tool":
            num_to_compress += 1
        return num_to_compress

    async def _check_and_compress_context(self):
        """
        Checks if the current context exceeds a threshold and performs recursive compression.
        The threshold is determined by llm_config.max_context_tokens.
        """
        threshold = self.agent_definition.llm_config.max_context_tokens
        if threshold is None:
            return

        context = self.memory_manager.get_llm_context()
        if not context:
            return

        current_tokens = self.llm_provider.count_tokens(context)

        ### We trigger compression when we reach 90% of the threshold to be safe
        if current_tokens < (threshold * 0.9):
            return

        logger.info(
            f"Context threshold reached ({current_tokens}/{threshold}). Starting recursive compression..."
        )

        messages = self.memory_manager.get_memory()
        ### We'll compress the first 60% of messages
        num_to_compress = int(len(messages) * 0.6)

        if num_to_compress < 2:
            logger.warning("Not enough messages to compress effectively.")
            return

        ### Never split a tool_call/tool group: push the boundary forward so the KEPT
        ### side never starts with orphan role="tool" messages (which would 400).
        num_to_compress = self._adjust_compress_boundary(messages, num_to_compress)

        messages_to_summarize = messages[:num_to_compress]
        remaining_messages = messages[num_to_compress:]

        history_text = ""
        for m in messages_to_summarize:
            history_text += f"{m.role.upper()}: {m.content}\n"

        summary_prompt = [
            {
                "role": "system",
                "content": (
                    "You are an expert memory management assistant. "
                    "Your task is to summarize the following conversation history very concisely but technically. "
                    "Preserve entities, actions performed, tool results, and pending tasks. "
                    "The summary will be used as future context for the agent."
                ),
            },
            {
                "role": "user",
                "content": f"Summarize the following conversation history:\n\n{history_text}\n\nTechnical and structured summary:",
            },
        ]

        try:
            logger.info(f"Summarizing {num_to_compress} old messages...")
            response = await self.llm_provider.generate(summary_prompt)
            summary_content = response.get_content()

            if not summary_content:
                logger.error("Failed to generate summary content.")
                return

            summary_message = Message(
                role="assistant",
                content=f"[PREVIOUS CONTEXT SUMMARY]: {summary_content}",
                timestamp=datetime.now(),
                agent_name="system_compressor",
            )

            new_memory = [summary_message] + remaining_messages
            self.memory_manager.replace_memory(new_memory)

            new_tokens = self.llm_provider.count_tokens(self.memory_manager.get_llm_context())
            logger.info(f"Compression complete. New token count: {new_tokens}")

        except Exception as e:
            logger.error(f"Error during context compression: {e}")

    def _build_handoff_tools(self) -> List[Dict[str, Any]]:
        """Build handoff tools from agent's allowed handoffs with descriptions from registry"""
        handoff_tools = []
        for target_agent_name in self.agent_definition.handoffs:
            try:
                ### Get agent description from registry
                target_agent = agent_registry.get_agent(target_agent_name)
                agent_description = target_agent.description or f"Agent: {target_agent_name}"

                handoff_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": f"transfer_to_{target_agent_name}",
                            "description": f"Transfer control to {target_agent_name}. {agent_description}",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "reason": {
                                        "type": "string",
                                        "description": "Explanation of why you are transferring to this agent",
                                    }
                                },
                                "required": ["reason"],
                            },
                        },
                    }
                )
                logger.info(f"Handoff tool created: transfer_to_{target_agent_name}")
            except ValueError as e:
                logger.warning(
                    f"Handoff target agent '{target_agent_name}' not found in registry: {e}"
                )
            except Exception as e:
                logger.error(f"Failed to create handoff tool for {target_agent_name}: {e}")

        return handoff_tools

    def _parse_and_validate_args(self, function_name, raw_arguments):
        """Parse a tool call's arguments as JSON and validate them against the tool's
        generated schema.

        Returns ``(args_dict, None)`` on success, or ``(None, error_message)`` when the
        payload is malformed or does not match the schema, so the caller can hand the
        error back to the model (as a tool result) and let it self-correct, instead of
        letting a bad model output crash the whole loop.
        """
        try:
            if raw_arguments is None or raw_arguments == "":
                args = {}
            elif isinstance(raw_arguments, str):
                args = json.loads(raw_arguments)
            else:
                args = raw_arguments
        except (json.JSONDecodeError, TypeError) as exc:
            return None, (
                f"ERROR: could not parse the arguments for tool '{function_name}' as "
                f"JSON ({exc}). Resend the tool call with a single valid JSON object "
                f"as its arguments."
            )

        if not isinstance(args, dict):
            return None, (
                f"ERROR: arguments for tool '{function_name}' must be a JSON object, "
                f"got {type(args).__name__}. Resend the tool call with a JSON object."
            )

        ### Validate against the tool's generated pydantic schema when available.
        ### Handoff tools (transfer_to_*) are synthetic and have no registered model.
        if not function_name.startswith("transfer_to_") and (
            function_name in tool_registry.get_tool_list()
        ):
            model = getattr(tool_registry.get_tool(function_name), "pydantic_model", None)
            if model is not None:
                try:
                    model.model_validate(args)
                except Exception as exc:  # pydantic ValidationError (and anything odd)
                    return None, (
                        f"ERROR: arguments for tool '{function_name}' do not match its "
                        f"schema: {exc}. Fix the arguments and call the tool again."
                    )

        return args, None

    def _validate_handoff(self, target_agent_name: str) -> Optional[str]:
        """Return an error message if the ACTIVE agent may not hand off to the target."""
        allowed = [
            name for name in self.agent_definition.handoffs if name in agent_registry._agents
        ]
        if target_agent_name in allowed:
            return None
        return (
            f"HANDOFF DENIED: agent '{self.agent_definition.name}' cannot transfer to "
            f"'{target_agent_name}'. Allowed targets: {', '.join(allowed) or 'none'}."
        )

    def _skip_tool_calls(self, tool_calls, target_agent_name: str) -> List[ToolResultEvent]:
        """Answer, WITHOUT executing them, the calls left in a batch after a handoff.

        Every tool_call needs a tool reply right after its assistant message, otherwise
        the history is invalid for the next LLM request.
        """
        events = []
        for tool_call in tool_calls:
            name = tool_call.function.name
            result = (
                f"SKIPPED: not executed because control was transferred to {target_agent_name}."
            )
            logger.info(f"Tool call '{name}' skipped after handoff to {target_agent_name}")
            self.memory_manager.add_memory(
                Message(
                    role="tool",
                    content=result,
                    timestamp=datetime.now(),
                    tool_call_id=tool_call.id,
                    name=name,
                    agent_name=self.agent_definition.name,
                )
            )
            events.append(ToolResultEvent(tool_name=name, tool_args={}, result=result))
        return events

    async def run_loop(self, user_input: str) -> AsyncIterator[Union[str, HandoffRequest]]:
        """
        Execute the agent loop. Yields chunks of text or HandoffRequest.
        """
        if user_input:  ### Only add user input if provided (may be empty on handoff continuation)
            self.memory_manager.add_memory(
                Message(role="user", content=user_input, timestamp=datetime.now())
            )

        ### General/interactive loop budget: max LLM<->tool cycles for THIS user
        ### message (loop_count is reset per user query by the CLI).
        max_iterations = settings.get("agent.max_iterations", DEFAULT_MAX_ITERATIONS)
        ### Why the loop ends. Assume exhaustion unless we break out on a final answer.
        stop_reason = "MAX_ITERATIONS"

        while self.loop_count < max_iterations:
            ### Check and compress context if needed
            await self._check_and_compress_context()

            context = self.memory_manager.get_llm_context()

            if self.agent_definition.system_prompt is not None:
                context.insert(
                    0, {"role": "system", "content": self.agent_definition.system_prompt}
                )

            ### Use generate_stream to get chunks and yield them
            chunks = []

            async for chunk in self.llm_provider.generate_stream(
                context, tools_schema=self.all_tools_schema
            ):
                chunks.append(chunk)
                ### Try to yield content delta
                try:
                    delta = chunk.choices[0].delta
                    if hasattr(delta, "content") and delta.content:
                        yield delta.content
                except (AttributeError, IndexError):
                    pass

            ### Rebuild the complete response from chunks
            response = self.llm_provider.rebuild_response(chunks)

            if response.is_tool_call():
                tool_calls = response.get_tool_calls()

                ### Yield event to signal tools are about to be called
                yield ToolCallEvent(tool_calls=tool_calls)

                self.memory_manager.add_memory(
                    Message(
                        role="assistant",
                        content=response.get_content(),
                        timestamp=datetime.now(),
                        tool_calls=tool_calls,
                        agent_name=self.agent_definition.name,
                    )
                )

                for index, tool_call in enumerate(tool_calls):
                    function_name = tool_call.function.name
                    tool_call_id = tool_call.id

                    ### Parse/validate args WITHOUT crashing the loop on bad model output.
                    ### On failure, return a clear tool-result error paired with this
                    ### tool_call_id (so the assistant/tool history stays valid) and move on.
                    function_args, args_error = self._parse_and_validate_args(
                        function_name, tool_call.function.arguments
                    )
                    if args_error is not None:
                        logger.warning(f"Rejected tool call '{function_name}': {args_error}")
                        yield ToolResultEvent(
                            tool_name=function_name, tool_args={}, result=args_error
                        )
                        self.memory_manager.add_memory(
                            Message(
                                role="tool",
                                content=args_error,
                                timestamp=datetime.now(),
                                tool_call_id=tool_call_id,
                                name=function_name,
                                agent_name=self.agent_definition.name,
                            )
                        )
                        continue

                    ### Check if this is a handoff request
                    if function_name.startswith("transfer_to_"):
                        target_agent_name = function_name.replace("transfer_to_", "")

                        ### Reject targets this agent may not hand off to. The active agent
                        ### does not change, so the rest of the batch keeps its identity.
                        handoff_error = self._validate_handoff(target_agent_name)
                        if handoff_error is not None:
                            logger.warning(handoff_error)
                            yield ToolResultEvent(
                                tool_name=function_name,
                                tool_args=function_args,
                                result=handoff_error,
                            )
                            self.memory_manager.add_memory(
                                Message(
                                    role="tool",
                                    content=handoff_error,
                                    timestamp=datetime.now(),
                                    tool_call_id=tool_call_id,
                                    name=function_name,
                                    agent_name=self.agent_definition.name,
                                )
                            )
                            continue

                        reason = function_args.get("reason", "No reason provided")

                        logger.info(
                            f"Handoff requested from {self.agent_definition.name} to {target_agent_name}"
                        )
                        logger.info(f"Handoff reason: {reason}")

                        ### Add handoff message to memory
                        self.memory_manager.add_memory(
                            Message(
                                role="tool",
                                content=f"[Transferring to {target_agent_name}]",
                                timestamp=datetime.now(),
                                tool_call_id=tool_call_id,
                                name=function_name,
                                agent_name=self.agent_definition.name,
                            )
                        )

                        ### The handoff ends this batch: the remaining calls were requested by
                        ### the outgoing agent and must not run as the new one.
                        for skipped_event in self._skip_tool_calls(
                            tool_calls[index + 1 :], target_agent_name
                        ):
                            yield skipped_event

                        ### Yield AgentChange event
                        yield AgentChange(new_agent_name=target_agent_name, reason=reason)
                        return

                    ### Regular tool execution
                    logger.info(f"Executing tool: {function_name}.")
                    logger.debug(f"Executing tool: {function_name} with args: {function_args}")

                    try:
                        tool_result = await self.tool_executor.execute(
                            function_name, function_args, agent_name=self.agent_definition.name
                        )

                        ### Yield tool result event for display
                        yield ToolResultEvent(
                            tool_name=function_name,
                            tool_args=function_args,
                            result=str(tool_result),
                        )

                        self.memory_manager.add_memory(
                            Message(
                                role="tool",
                                content=str(tool_result),
                                timestamp=datetime.now(),
                                tool_call_id=tool_call_id,
                                name=function_name,
                                agent_name=self.agent_definition.name,
                            )
                        )

                        logger.debug(f"Tool {function_name} executed successfully")
                    except ScopeViolation as sv:
                        ### Out-of-scope target. In interactive chat, ask the operator to
                        ### authorize it (approval_callback). If approved, add it to the
                        ### SESSION scope and re-execute the SAME tool exactly ONCE. The
                        ### first attempt never reached the driver (scope is checked before
                        ### execution), so re-executing causes no duplicate side effects.
                        approved = False
                        if self.approval_callback is not None:
                            try:
                                approved = bool(
                                    self.approval_callback(
                                        sv.target, function_name, function_args
                                    )
                                )
                            except Exception as cb_err:
                                logger.error(f"Approval callback failed: {cb_err}")
                                approved = False

                        if approved:
                            logger.info(
                                f"Operator authorized out-of-scope target '{sv.target}'; "
                                f"adding to session scope and re-executing once."
                            )
                            self.tool_executor.scope.add_target(sv.target)
                            try:
                                tool_result = await self.tool_executor.execute(
                                    function_name,
                                    function_args,
                                    agent_name=self.agent_definition.name,
                                )
                                yield ToolResultEvent(
                                    tool_name=function_name,
                                    tool_args=function_args,
                                    result=str(tool_result),
                                )
                                self.memory_manager.add_memory(
                                    Message(
                                        role="tool",
                                        content=str(tool_result),
                                        timestamp=datetime.now(),
                                        tool_call_id=tool_call_id,
                                        name=function_name,
                                        agent_name=self.agent_definition.name,
                                    )
                                )
                            except Exception as e:
                                ### Covers ScopeViolation on a second out-of-scope target in
                                ### the same command (no re-prompt): report, don't loop.
                                err = f"Error after approval: {str(e)}"
                                logger.error(err)
                                yield ToolResultEvent(
                                    tool_name=function_name,
                                    tool_args=function_args,
                                    result=err,
                                )
                                self.memory_manager.add_memory(
                                    Message(
                                        role="tool",
                                        content=err,
                                        timestamp=datetime.now(),
                                        tool_call_id=tool_call_id,
                                        name=function_name,
                                        agent_name=self.agent_definition.name,
                                    )
                                )
                        else:
                            ### No approval (operator said no, no callback, or no TTY): block.
                            blocked_msg = (
                                f"BLOCKED: target '{sv.target}' is out of scope. "
                                f"The command was NOT executed. Ask the operator to authorize "
                                f"this target before retrying, or work on an in-scope target."
                            )
                            logger.warning(
                                f"Tool '{function_name}' blocked by scope: {sv.target}"
                            )
                            yield ToolResultEvent(
                                tool_name=function_name,
                                tool_args=function_args,
                                result=blocked_msg,
                            )
                            self.memory_manager.add_memory(
                                Message(
                                    role="tool",
                                    content=blocked_msg,
                                    timestamp=datetime.now(),
                                    tool_call_id=tool_call_id,
                                    name=function_name,
                                    agent_name=self.agent_definition.name,
                                )
                            )
                    except Exception as e:
                        logger.error(f"Error executing tool {function_name}: {e}")
                        error_msg = f"Error: {str(e)}"

                        ### Yield error as tool result
                        yield ToolResultEvent(
                            tool_name=function_name, tool_args=function_args, result=error_msg
                        )

                        self.memory_manager.add_memory(
                            Message(
                                role="tool",
                                content=error_msg,
                                timestamp=datetime.now(),
                                tool_call_id=tool_call_id,
                                name=function_name,
                                agent_name=self.agent_definition.name,
                            )
                        )

            else:
                self.memory_manager.add_memory(
                    Message(
                        role="assistant",
                        content=response.get_content(),
                        timestamp=datetime.now(),
                        agent_name=self.agent_definition.name,
                    )
                )
                stop_reason = "COMPLETED"
                break

            self.loop_count += 1

        ### No handoff occurred (handoff returns earlier). Record WHY we stopped:
        ### COMPLETED = produced a final answer; MAX_ITERATIONS = exhausted the budget.
        if stop_reason == "MAX_ITERATIONS":
            logger.warning(
                f"run_loop stopped: reason=MAX_ITERATIONS "
                f"(reached {max_iterations} iterations for agent '{self.agent_definition.name}')"
            )
        else:
            logger.info(
                f"run_loop stopped: reason={stop_reason} "
                f"(agent '{self.agent_definition.name}')"
            )
