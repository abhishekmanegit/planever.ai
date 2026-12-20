import { memo, useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import CodeBlock from "./CodeBlock";

const REMARK_PLUGINS = [remarkGfm];

function MarkdownMessage({ content, theme }) {
  const components = useMemo(
    () => ({
      pre: ({ children }) => <>{children}</>,
      code({ node, inline, className, children, ...props }) {
        const match = /language-([\w-]+)/.exec(className || "");
        const value = String(children).replace(/\n$/, "");
        const isBlock = Boolean(match) || value.includes("\n");
        if (isBlock && !inline) {
          return <CodeBlock code={value} language={match?.[1]} theme={theme} />;
        }
        return (
          <code className="inline-code" {...props}>
            {children}
          </code>
        );
      },
      a: ({ node, children, ...props }) => (
        <a {...props} target="_blank" rel="noreferrer">
          {children}
        </a>
      ),
    }),
    [theme],
  );

  return (
    <div className="markdown">
      <ReactMarkdown remarkPlugins={REMARK_PLUGINS} components={components}>
        {content}
      </ReactMarkdown>
    </div>
  );
}

export default memo(MarkdownMessage);
