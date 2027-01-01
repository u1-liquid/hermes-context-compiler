package main

import (
	"bufio"
	"encoding/json"
	"encoding/xml"
	"os"
	"sort"
	"strconv"
	"strings"
)

type Property struct {
	Name  string `xml:"name,attr"`
	Value string `xml:"value,attr"`
}
type Failure struct {
	Message string `xml:"message,attr"`
	Text    string `xml:",chardata"`
}
type Case struct {
	Name  string     `xml:"name,attr"`
	Fail  []Failure  `xml:"failure"`
	Other []struct{} `xml:",any"`
}
type Suite struct {
	XMLName  xml.Name   `xml:"testsuite"`
	Name     string     `xml:"name,attr"`
	Tests    string     `xml:"tests,attr"`
	Failures string     `xml:"failures,attr"`
	Errors   string     `xml:"errors,attr"`
	Skipped  string     `xml:"skipped,attr"`
	Props    []Property `xml:"properties>property"`
	Cases    []Case     `xml:"testcase"`
	Other    []struct{} `xml:",any"`
}
type Facts struct {
	Events                      string `json:",omitempty"`
	Suite, Revision, Conditions string
	Total                       int
	Failed                      map[string]string
	Lines                       map[string]int
	Passed                      []string `json:",omitempty"`
}
type Object = map[string]any
type Frame struct {
	Generation                                         int
	Fingerprint                                        string
	Previous                                           []*Facts
	ID, Scope, Model, Operation, Body, Version, Target string
	Budget, Prior                                      int
	Facts                                              *Facts
	Details                                            Object
	Request                                            Object
}

func encode(v any) string { b, _ := json.Marshal(v); return string(b) }
func inspect(body string) *Facts {
	lines := strings.Split(strings.TrimSuffix(body, "\n"), "\n")
	if strings.HasPrefix(body, "{") {
		f := &Facts{Suite: "jsonl", Total: len(lines), Failed: map[string]string{}, Lines: map[string]int{}}
		events := make([][]json.RawMessage, 0, len(lines))
		for i, line := range lines {
			var event Object
			if json.Unmarshal([]byte(line), &event) != nil {
				return nil
			}
			// Reject ambiguous or undocumented fields rather than discard their meaning.
			dec := json.NewDecoder(strings.NewReader(line))
			dec.Token()
			n := 0
			for dec.More() {
				dec.Token()
				var val json.RawMessage
				if dec.Decode(&val) != nil {
					return nil
				}
				n++
			}
			if n != len(event) {
				return nil
			}
			for k := range event {
				if k != "msg" && k != "time" && k != "level" && k != "detail" {
					return nil
				}
			}
			msg, ok := event["msg"].(string)
			if !ok || msg == "" {
				return nil
			}
			switch event["time"].(type) {
			case string, float64:
			default:
				return nil
			}
			// Keep the original numeric spelling through the Python round trip.
			var raw map[string]json.RawMessage
			if json.Unmarshal([]byte(line), &raw) != nil {
				return nil
			}
			row := []json.RawMessage{raw["time"], raw["level"], raw["msg"]}
			if detail, present := raw["detail"]; present {
				if _, ok := event["detail"].(string); !ok {
					return nil
				}
				row = append(row, detail)
			}
			events = append(events, row)
			switch event["level"] {
			case "INFO", "DEBUG", "TRACE":
				continue
			case "WARN", "ERROR", "FATAL":
			default:
				return nil
			}
			key := strconv.Itoa(i + 1)
			f.Lines[key] = i + 1
			f.Failed[key] = encode(raw)
		}
		if len(f.Lines) == 0 {
			return nil
		}
		f.Events = encode(events)
		return f
	}
	var s Suite
	if xml.Unmarshal([]byte(body), &s) != nil || s.Name == "" || s.Tests != strconv.Itoa(len(s.Cases)) || len(s.Cases) == 0 || s.Errors != "0" || s.Skipped != "0" || len(s.Other) > 0 || len(lines) != len(s.Cases)+3 {
		return nil
	}
	f := &Facts{Suite: s.Name, Total: len(s.Cases), Failed: map[string]string{}, Lines: map[string]int{}}
	if len(s.Props) != 2 {
		return nil
	}
	for _, p := range s.Props {
		switch p.Name {
		case "revision":
			f.Revision = p.Value
		case "conditions":
			f.Conditions = p.Value
		}
	}
	if f.Revision == "" || f.Conditions == "" {
		return nil
	}
	seen := map[string]bool{}
	for i, c := range s.Cases {
		var row Case
		if c.Name == "" || seen[c.Name] || len(c.Other) > 0 || len(c.Fail) > 1 || xml.Unmarshal([]byte(lines[i+2]), &row) != nil || row.Name != c.Name {
			return nil
		}
		seen[c.Name] = true
		if len(c.Fail) == 1 {
			if c.Fail[0].Message == "" {
				return nil
			}
			f.Failed[c.Name] = c.Fail[0].Message
			f.Lines[c.Name] = i + 3
		} else {
			f.Passed = append(f.Passed, c.Name)
		}
	}
	if s.Failures != strconv.Itoa(len(f.Failed)) {
		return nil
	}
	return f
}

// Group adjacent levels only. Keep raw values, optional detail and original order.
func groupLevels(events string) ([]any, bool) {
	var rows [][]json.RawMessage
	if json.Unmarshal([]byte(events), &rows) != nil || len(rows) == 0 {
		return nil, false
	}
	var runs []any
	var level json.RawMessage
	var group [][]json.RawMessage
	for _, row := range rows {
		if len(row) != 3 && len(row) != 4 {
			return nil, false
		}
		if string(level) != string(row[1]) {
			if len(group) > 0 {
				runs = append(runs, []any{level, group})
			}
			level, group = row[1], nil
		}
		group = append(group, append([]json.RawMessage{row[0]}, row[2:]...))
	}
	return append(runs, []any{level, group}), true
}

func handle(q Frame) Object {
	r := Object{"id": q.ID, "scope": q.Scope, "model": q.Model, "generation": q.Generation, "fingerprint": q.Fingerprint}
	switch q.Operation {
	case "terminal":
		text, ok := q.Request["output"].(string)
		if !ok {
			return r
		}
		lines := strings.Split(text, "\n")
		parts := []any{}
		for i := 0; i < len(lines); {
			j := i + 1
			for j < len(lines) && lines[j] == lines[i] {
				j++
			}
			if j == i+1 {
				parts = append(parts, lines[i])
			} else {
				parts = append(parts, Object{"line": lines[i], "count": j - i})
			}
			i = j
		}
		q.Request["output"] = parts
		q.Request["encoding"] = "ordered lines; count repeats line"
		if result := encode(q.Request); len(result)*2 <= len(q.Body) {
			r["text"] = result
		}
	case "inspect":
		r["facts"] = inspect(q.Body)
	case "delta":
		open := map[string]bool{}
		for _, p := range q.Previous {
			if p.Suite != q.Facts.Suite || p.Revision != q.Facts.Revision || p.Conditions != q.Facts.Conditions {
				continue
			}
			for name := range p.Failed {
				open[name] = true
			}
		}
		// Case overlap describes coverage in this report, never resolution.
		overlap, remaining := false, []string{}
		for _, name := range q.Facts.Passed {
			if open[name] {
				overlap = true
				delete(open, name)
			}
		}
		for name := range open {
			remaining = append(remaining, name)
		}
		sort.Strings(remaining)
		if overlap && len(q.Facts.Failed) == 0 {
			text := encode(Object{"suite": q.Facts.Suite, "revision": q.Facts.Revision, "conditions": q.Facts.Conditions, "passed": q.Facts.Passed, "unverified": remaining, "linkage": "unknown", "coverage": "this report only"})
			if len(text) < len(q.Body) {
				r["text"] = text
			}
		}
	case "render":
		f := q.Facts
		if f == nil || len(q.Details) != len(f.Failed) {
			return r
		}
		m := Object{"target": q.Target, "version": q.Version, "suite": f.Suite, "revision": f.Revision, "conditions": f.Conditions, "tests": f.Total, "failed": f.Failed, "passed": len(f.Passed), "details": q.Details}
		if f.Revision == "" {
			m = Object{"format": "jsonl", "target": q.Target, "version": q.Version, "lines": f.Total, "columns": []string{"time", "level", "msg", "detail?"}, "events": json.RawMessage(f.Events), "details": q.Details}
		}
		text := encode(Object{"marker": m})
		// Prior is a layout hint only. The fully converted request is still repriced.
		if f.Events != "" && len(q.Body) > 3*(q.Budget-q.Prior) {
			if runs, ok := groupLevels(f.Events); ok {
				delete(m, "events")
				m["columns"] = []string{"level", "rows: time,msg,detail?"}
				m["runs"] = runs
				if compact := encode(Object{"marker": m}); len(compact) < len(text) {
					text = compact
				}
			}
		}
		if len(text)*2 <= len(q.Body) || len(text) < len(q.Body) && (f.Events != "" || len(q.Body) > 3*q.Budget) {
			r["text"] = text
		}
	case "price":
		r["tokens"] = (len(encode(q.Request)) + 2) / 3
	}
	return r
}
func main() {
	in := bufio.NewReader(os.Stdin)
	out := json.NewEncoder(os.Stdout)
	for {
		line, err := in.ReadBytes('\n')
		if err != nil {
			return
		}
		var q Frame
		if json.Unmarshal(line, &q) != nil || out.Encode(handle(q)) != nil {
			return
		}
	}
}
